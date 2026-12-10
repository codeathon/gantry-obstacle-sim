"""The test's own Sphero tracker, independent of the chase stack's ferret detector.

Why a second tracker: the stimulus must not depend on the system under test. The stack's
AnimalDetector keeps learning everything into its background (a still ball fades in ~1–5 s
on the stripes) and drops a lone blob as "the toy" — so when the parked toy has faded into
the background, a lone ferret (or ball) is never tracked. Steering the Sphero by that track
would make its failures the stimulus's failures; scoring against it would hide them. This
tracker learns the empty arena while the ball is lifted, keeps learning everywhere except
under the ball (no fade, no ghost), ignores the toy, and gates on the ball's known size.
"""

from __future__ import annotations

import math

from basler.types import CameraFrame


ANIMAL_CORE_MM = 60.0  # a blob reaching this close to the ferret's centroid is the ferret
ANIMAL_FALLBACK_MM = 180.0
SIGN_FRAMES = 30  # frames of each before the ferret/ball sign split is decided  # no OpenCV: clear a disc this big instead (half a ferret + margin)


class FrameTap:
	"""Grabber wrapper that keeps the last frame it handed out."""

	def __init__(self, inner) -> None:
		self._inner = inner
		self.last: CameraFrame | None = None

	def __getattr__(self, name: str):
		# Why: Experiment reads backend, fov(), serial, model off the grabber.
		return getattr(self._inner, name)

	def retrieve_frame(self) -> CameraFrame | None:
		f = self._inner.retrieve_frame()
		if f is not None:
			self.last = f
		return f


class BallTracker:
	def __init__(self, px_to_mm, mm_to_px, gsd_mm_per_px: float, diameter_mm: float, step: int = 2,
			thresh: float = 18.0, lr: float = 0.005, gate_mm: float = 200.0) -> None:
		self.px_to_mm, self.mm_to_px = px_to_mm, mm_to_px
		self.step, self.thresh, self.lr = step, thresh, lr
		self.gsd = gsd_mm_per_px * step  # mm per tracker pixel
		self.r_px = diameter_mm / 2 / self.gsd
		self.area = math.pi * self.r_px ** 2
		self.gate_px = gate_mm / self.gsd
		self.bg = None
		self.prior: tuple[float, float] | None = None  # tracker px
		self._last_img = None
		self.n = 0
		self.park: tuple[float, float, float] | None = None  # toy (x, y, r) tracker px while learning
		# Prey mode: for this long after the last sighting, only take a blob near it (None: off).
		self.hold_prior_s: float | None = None
		self._prior_t = 0.0
		self._animal = None  # pixels of the ferret's blob this frame (prey mode)
		self.animal_lr_scale = 0.0  # learning rate under the ferret, × lr

	def _img(self, frame: CameraFrame):
		import numpy as np

		img = np.frombuffer(frame.pixels, np.uint8).reshape(frame.height_px, frame.width_px)
		return img[:: self.step, :: self.step].astype(np.float32)

	def note_toy(self, toy_mm: tuple[float, float], toy_r_mm: float) -> None:
		"""Where the toy sat while the empty arena was learned."""
		x, y = self.mm_to_px(*toy_mm)
		self.park = (x / self.step, y / self.step, toy_r_mm / self.gsd)

	def learn(self, frame: CameraFrame) -> None:
		"""Empty arena (ball lifted): running mean."""
		img = self._img(frame)
		self.n += 1
		self.bg = img if self.bg is None else self.bg + (img - self.bg) / min(self.n, 50)

	def learn_median(self, frames: list[CameraFrame]) -> None:
		"""Empty arena from frames with the ball at different spots: the per-pixel median
		drops the ball as long as it covered each pixel in under half of the frames."""
		import numpy as np

		stack = np.stack([self._img(f) for f in frames])
		self.bg = np.median(stack, axis=0).astype(stack.dtype)
		self.n = len(frames)

	def update(self, frame: CameraFrame, toy_mm: tuple[float, float], toy_r_mm: float,
			animal_mm: tuple[float, float] | None = None):
		"""Ball centre in arena mm, or None. animal_mm: a ferret's centroid (prey mode) — every
		blob that reaches into ANIMAL_CORE_MM of it is the animal and is dropped whole."""
		import numpy as np

		img = self._img(frame)
		if self.bg is None:
			self.bg = img
			return None
		mask = np.abs(img - self.bg) > self.thresh
		tx, ty = self.mm_to_px(*toy_mm)
		tx, ty, tr = tx / self.step, ty / self.step, toy_r_mm / self.gsd
		self._unpark(img, tx, ty)
		_clear_disc(mask, tx, ty, tr)
		self._animal = None
		if animal_mm is not None:
			self._drop_animal(mask, animal_mm)
		# Why: ball touching the toy merges into one blob whose remains sit just outside the
		# cleared disc; call that lost (the session backs off) rather than a position.
		blobs = [b for b in _blobs(mask) if math.hypot(b[0] - tx, b[1] - ty) > tr + 0.5 * self.r_px]
		now = frame.host_time_ns * 1e-9
		hit = self._pick(blobs, now)
		self._learn_around(img, hit)
		if hit is not None:
			self._prior_t = now
		if hit is not None or not self._holding(now):
			self.prior = hit
		if hit is None:
			return None
		return self.px_to_mm(hit[0] * self.step, hit[1] * self.step)

	def _drop_animal(self, mask, animal_mm) -> None:
		"""Clear every connected blob that reaches into a small core round the animal.

		Why whole blobs and not a disc: a disc round a 300 mm ferret's centroid cut its body
		in two, and the head and tail ends were ball-sized blobs the tracker then followed
		(dry run, 8 Dec 2026). A ball touching the ferret merges into its blob and goes too:
		that is the ferret holding it, which the session handles."""
		import numpy as np

		try:
			import cv2
		except ImportError:
			ax, ay = self.mm_to_px(*animal_mm)
			_clear_disc(mask, ax / self.step, ay / self.step, ANIMAL_FALLBACK_MM / self.gsd)
			return
		ax, ay = self.mm_to_px(*animal_mm)
		ax, ay = ax / self.step, ay / self.step
		# Why dilate first: stripes the ferret's fur matches split it into pieces.
		grown = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
		_, labels = cv2.connectedComponents(grown, connectivity=8)
		core = np.zeros(mask.shape, bool)
		_clear_disc(core, ax, ay, ANIMAL_CORE_MM / self.gsd, value=True)
		ids = np.unique(labels[core & (labels > 0)])
		if ids.size:
			body = np.isin(labels, ids)
			mask[body] = False
			self._animal = body

	def in_park(self, x_mm: float, y_mm: float) -> bool:
		"""Is (x, y) on the toy's start spot, while that spot has not yet been learned?"""
		if self.park is None:
			return False
		px, py = self.mm_to_px(x_mm, y_mm)
		return math.hypot(px / self.step - self.park[0], py / self.step - self.park[1]) < self.park[2] + 2 * self.r_px

	def clear_park(self) -> None:
		"""Learn the toy's start spot now. Why: a lock on that spot's ghost kept _unpark
		waiting for 'the ball' to leave it (3 Dec 2026, third run)."""
		if self.park is None or self._last_img is None:
			return
		import numpy as np

		px, py, pr = self.park
		disc = np.zeros(self.bg.shape, bool)
		_clear_disc(disc, px, py, pr + 2 * self.r_px, value=True)
		self.bg[disc] = self._last_img[disc]
		self.park, self.prior = None, None

	def _unpark(self, img, tx: float, ty: float) -> None:
		"""Once the toy has left its parking spot, learn that spot at once. Why: the toy was
		in the empty-arena picture, so its bare spot reads as a toy-sized blob; on 3 Dec 2026
		the tracker locked onto it for a whole run (a lock is never learned away)."""
		if self.park is None:
			return
		px, py, pr = self.park
		if math.hypot(tx - px, ty - py) < 2.0 * pr + self.r_px:
			return
		if self.prior is not None and math.hypot(self.prior[0] - px, self.prior[1] - py) < pr + 2 * self.r_px:
			return  # the ball is there now; try again when it has moved on
		import numpy as np

		disc = np.zeros(self.bg.shape, bool)
		_clear_disc(disc, px, py, pr + 2 * self.r_px, value=True)
		self.bg[disc] = img[disc]
		self.park = None

	def _holding(self, now: float) -> bool:
		"""Still inside hold_prior_s of the last sighting (only when hold_prior_s is set)."""
		return self.hold_prior_s is not None and self.prior is not None and now - self._prior_t < self.hold_prior_s

	def _pick(self, blobs, now: float = 0.0, scale: float = 1.0):
		ok = [b for b in blobs if 0.3 * scale * self.area <= b[2] <= 3.5 * self.area]
		if not ok:
			return None
		if self.prior is not None:
			near = min(ok, key=lambda b: math.hypot(b[0] - self.prior[0], b[1] - self.prior[1]))
			if math.hypot(near[0] - self.prior[0], near[1] - self.prior[1]) <= self.gate_px:
				return near[0], near[1]
			alt = getattr(self, "near_px", None)
			if alt is not None:
				# Why: a ferret that carried the ball off drops it next to itself.
				near = min(ok, key=lambda b: math.hypot(b[0] - alt[0], b[1] - alt[1]))
				if math.hypot(near[0] - alt[0], near[1] - alt[1]) <= self.gate_px:
					return near[0], near[1]
			# Why: a ball hidden under a ferret comes back where it went (or wherever the
			# ferret carried it, near enough); jumping straight to the best blob elsewhere
			# locked onto a ghost that, being the 'ball', was then never learned away.
			if self._holding(now):
				return None
		best = min(ok, key=lambda b: abs(b[2] - self.area))
		return best[0], best[1]

	def forget(self, x_mm: float, y_mm: float) -> None:
		"""Learn the area round a wrongly tracked spot into the background at once and drop
		the prior. Why: masked learning keeps whatever it locks onto, so a lock on the
		wrong blob (a remnant of ball + toy) would otherwise never let go."""
		px, py = self.mm_to_px(x_mm, y_mm)
		if self._last_img is not None:
			import numpy as np

			disc = np.zeros(self.bg.shape, bool)
			_clear_disc(disc, px / self.step, py / self.step, 2.0 * self.r_px, value=True)
			self.bg[disc] = self._last_img[disc]
		self.prior = None

	def _learn_around(self, img, hit) -> None:
		# Why: learn everything except the ball, so it never fades and leaves no ghost;
		# the toy and its old parking spot are learned away.
		self._last_img = img
		upd = self.bg + self.lr * (img - self.bg)
		if hit is not None and getattr(self, "keep_last_seen", False):
			self._last_seen = hit
		spot = hit if hit is not None else getattr(self, "_last_seen", None)
		if spot is not None:
			import numpy as np

			# Why the last-seen spot too (rig trial, 9 Dec 2026): a still ball missed for one
			# frame was learned into the background at lr per frame (≈ 1 s at 200 fps), then
			# never found until it moved — 31% of frames unseen and an 8 s 'not tracked' abort.
			# The floor under it stays as it was learned, so if the ball has gone there is no ghost.
			keep = np.zeros(img.shape, bool)
			_clear_disc(keep, spot[0], spot[1], 1.6 * self.r_px, value=True)
			upd[keep] = self.bg[keep]
		a = getattr(self, "_animal", None)
		if a is not None:
			# Why: a ferret learned in as it passes leaves a fading trail of ghost blobs, and
			# one of them was taken for the ball the moment the real one was hidden (dry run).
			upd[a] = self.bg[a] + self.lr * self.animal_lr_scale * (img[a] - self.bg[a])
		self.bg = upd


HEAD_END_MM = 60.0  # thickness is measured over the outline within this of each end
HEAD_RUN_MM_S = 100.0  # faster than this, the end the ferret runs toward counts as the head
HEAD_KEEP = 0.5  # evidence total held for the current head; flips at -HEAD_KEEP
HEAD_FLIP_S = 0.5  # evidence of 1 a frame moves the total by 1 per this long (~0.5 s to flip)
HEAD_VEL_S = 0.1  # body velocity for that is smoothed over about this long
HEAD_THRESH = 25.0  # grey levels darker than the floor that count as ferret for head finding


def _body_ends(body, hit, ball_r_px: float, end_px: float):
	"""(end a, end b, centre, thickness at a, thickness at b) of a body mask, tracker px; the
	ball disc is filled in when it touches the body. None for a tiny mask."""
	import cv2
	import numpy as np

	ys, xs = np.nonzero(body)
	if len(xs) < 30:
		return None
	x0, y0 = int(xs.min()) - 2, int(ys.min()) - 2
	crop = np.zeros((int(ys.max()) - y0 + 3, int(xs.max()) - x0 + 3), np.uint8)
	crop[ys - y0, xs - x0] = 1
	if hit is not None:
		bx, by = hit[0] - x0, hit[1] - y0
		r = ball_r_px * 1.6
		if -r <= bx <= crop.shape[1] + r and -r <= by <= crop.shape[0] + r:
			disc = np.zeros_like(crop)
			cv2.circle(disc, (int(round(bx)), int(round(by))), int(round(r)), 1, -1)
			if (disc & cv2.dilate(crop, np.ones((5, 5), np.uint8))).any():
				crop |= disc
	ys, xs = np.nonzero(crop)
	pts = np.stack([xs, ys], 1).astype(float)
	c = pts.mean(0)
	a = pts[np.argmax(((pts - c) ** 2).sum(1))]
	b = pts[np.argmax(((pts - a) ** 2).sum(1))]
	dt = cv2.distanceTransform(crop, cv2.DIST_L2, 5)

	def thick(e):
		near = ((pts - e) ** 2).sum(1) < end_px * end_px
		return float(dt[ys[near], xs[near]].mean())

	off = np.array([x0, y0], float)
	return tuple(a + off), tuple(b + off), tuple(c + off), thick(a), thick(b)


def _clear_disc(mask, cx: float, cy: float, r: float, value: bool = False) -> None:
	import numpy as np

	h, w = mask.shape
	x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 2)
	y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 2)
	if x0 >= x1 or y0 >= y1:
		return
	yy, xx = np.ogrid[y0:y1, x0:x1]
	mask[y0:y1, x0:x1][(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = value


def _blobs(mask) -> list[tuple[float, float, float]]:
	"""(x, y, area) in tracker px."""
	import numpy as np

	try:
		import cv2
	except ImportError:
		from vision.detect import _numpy_blobs

		return [(b.x_px, b.y_px, b.area_px) for b in _numpy_blobs(mask, 1.0)]
	n, _, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
	return [(float(cent[i][0]), float(cent[i][1]), float(stats[i][cv2.CC_STAT_AREA])) for i in range(1, n)]


class SceneTracker(BallTracker):
	"""Prey mode: the ball AND the ferret from one background model.

	Why not the chase stack's AnimalDetector for the ferret: it learns everything into its
	background (lr 0.002/frame), so a ferret resting by the ball faded in a few seconds and
	left a ghost it then tracked 100+ mm off (dry run, 8 Dec 2026). Here the background is
	the empty arena, learned on around the ball and (40× slower) under the ferret, so a
	still ferret stays seen and leaves no trail. The ferret is the biggest blob (nearest
	the last one if several), the ball the ball-sized blob in what is left.
	"""

	def __init__(self, *a, ferret_min_mm2: float = 2500.0, ferret_gate_mm: float = 300.0, **kw) -> None:
		import numpy as np

		super().__init__(*a, **kw)
		self.ferret_min_px = ferret_min_mm2 / (self.gsd * self.gsd)
		self.ferret_gate_px = ferret_gate_mm / self.gsd
		# Why 0.005: at 0.025 a ferret resting 10 s by the ball was a fifth learned in, and the
		# ghost it left was taken for the ball (dry run, 8 Dec 2026).
		self.animal_lr_scale = 0.005
		self.keep_last_seen = True  # don't learn the ball's last-seen spot while it is unseen
		self.near_px: tuple[float, float] | None = None  # also accept the ball near here (held: the ferret)
		self.find_ferret = False  # Why: off until the ferret is in (an arm placing the ball is not it)
		self.ferret_prior: tuple[float, float] | None = None
		# Sign split: None until learned; then the ferret's sign (−1 darker than the floor).
		self.split: int | None = None
		self.ball_share = 1.0  # share of the ball's disc of the opposite sign
		self.nose_mm = None  # ferret's nose / tail tip this frame (mm), from _head
		self.tail_mm = None
		self._head_prev = None  # (t, centre px, nose px)
		self._head_v = (0.0, 0.0)  # smoothed body velocity, tracker px/s
		self._head_acc = 0.0  # running evidence for the current head (_head_score)
		self._fsign = np.zeros(3)  # Σ brighter share, Σ darker share, frames
		self._bsign = np.zeros(3)

	def near_ferret(self, on: bool) -> None:
		"""While the ferret holds the ball, also look for it next to the ferret."""
		self.near_px = self.ferret_prior if on else None

	def update_scene(self, frame: CameraFrame):
		"""(ball mm or None, ferret mm or None)."""
		import numpy as np

		img = self._img(frame)
		if self.bg is None:
			self.bg = img
			return None, None
		diff = img - self.bg
		s = self.split
		if s is not None and self.find_ferret:
			# Why: a dark ferret nosing a bright ball is one blob in |diff|, so the ball was
			# 'held' whenever the animal sniffed it (rig video, 8 Dec 2026: 42% of frames);
			# by sign they stay apart: the ferret is the darker pixels, the ball the brighter.
			self._animal = self._ferret_body(s * diff > self.thresh)
			mask, scale = -s * diff > self.thresh, self.ball_share
		else:
			mask, scale = np.abs(diff) > self.thresh, 1.0
			self._animal = self._ferret_body(mask) if self.find_ferret else None
			if self._animal is not None:
				mask[self._animal] = False
		now = frame.host_time_ns * 1e-9
		hit = self._pick(_blobs(mask), now, scale)
		self._head(self._head_mask(diff), hit, now)
		self._learn_sign(diff, hit)
		self._learn_around(img, hit)
		if hit is not None:
			self._prior_t = now
		if hit is not None or not self._holding(now):
			self.prior = hit
		ball = self.px_to_mm(hit[0] * self.step, hit[1] * self.step) if hit else None
		f = self.ferret_prior
		return ball, (self.px_to_mm(f[0] * self.step, f[1] * self.step) if f and self._animal is not None else None)

	def _head_mask(self, diff):
		"""The ferret for head finding: its blob, but only pixels HEAD_THRESH off the floor, and
		closed rather than grown. Why: the blob's looser threshold (18) and 5×5 growth take in the
		soft shadow and pad the thin tail until it reads as thick as the head (10 Dec 2026: the
		nose went to the tail in ~5–10% of frames; with this mask, as checked by eye)."""
		import cv2
		import numpy as np

		if self._animal is None:
			return None
		# Why a box round the ferret: closing the whole frame cost ~1.5 ms a frame, and the rig
		# fell from 199 to ~155 frames/s (10 Dec 2026).
		x, y, w, h = cv2.boundingRect(self._animal.astype(np.uint8))
		if w == 0 or h == 0:
			return None
		d = diff[y:y + h, x:x + w]
		off = np.abs(d) if self.split is None else self.split * d  # split: the ferret's sign
		strict = (off > max(self.thresh, HEAD_THRESH)).astype(np.uint8)
		strict = cv2.morphologyEx(strict, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
		return (strict > 0) & self._animal[y:y + h, x:x + w], (x, y)

	def _head(self, body, hit, now: float) -> None:
		"""Nose and tail tip of the ferret's outline → self.nose_mm / self.tail_mm (None if no
		ferret). The two far ends of the outline; the thicker end is the head (tail ~2 cm across,
		head 4–5 cm), with the end it runs toward; evidence is summed over time so the head
		flips only on steady evidence (_head_score). A ball against the outline is filled in first (it cuts a hole that thins
		the head). Measured on a stricter outline (_head_mask). On two 10 Dec 2026 videos (4,500
		frames): agrees with an offline version checked by eye in 99% of frames; of the rest,
		20 frames wrong (head at a wall, tail curled)."""
		self.nose_mm = self.tail_mm = None
		if body is None:
			self._head_prev, self._head_v = None, (0.0, 0.0)
			return
		body, (bx0, by0) = body
		local = None if hit is None else (hit[0] - bx0, hit[1] - by0)
		ends = _body_ends(body, local, self.r_px, HEAD_END_MM / self.gsd)
		if ends is not None:
			sh = lambda p: (p[0] + bx0, p[1] + by0)  # box → frame px
			ends = (sh(ends[0]), sh(ends[1]), sh(ends[2]), ends[3], ends[4])
		if ends is None:
			return
		a, b, c, ta, tb = ends
		pv = self._head_prev
		if pv is not None and math.dist(b, pv[2]) < math.dist(a, pv[2]):
			a, b, ta, tb = b, a, tb, ta  # a = the end nearest the last frame's nose
		keep = self._head_score(a, b, c, ta, tb, now) > 0
		nose, tail = (a, b) if keep else (b, a)
		self._head_prev = (now, c, nose)
		self.nose_mm = self.px_to_mm(nose[0] * self.step, nose[1] * self.step)
		self.tail_mm = self.px_to_mm(tail[0] * self.step, tail[1] * self.step)

	def _head_score(self, a, b, c, ta: float, tb: float, now: float) -> float:
		"""Running evidence that end a (not b) is the head; > 0 keeps a. a is the end nearest
		the last frame's nose. Each frame adds this frame's evidence (thickness, and the running
		direction above HEAD_RUN_MM_S) over HEAD_FLIP_S; the head flips only once the total
		passes -HEAD_KEEP. Why (10 Dec 2026 trials): a fixed 0.8 hold to the last frame kept a
		wrong head for up to 3 s (ferret at a wall), and a decisive running cue flipped it to
		the tail whenever the ferret backed up; steady evidence now flips it in ~0.3–1 s."""
		pv = self._head_prev
		ev = (ta - tb) / max(ta, tb, 1e-9)  # + : a is the thicker end
		if pv is None or now <= pv[0]:
			self._head_acc = HEAD_KEEP if ev >= 0 else -HEAD_KEEP
			return self._head_acc
		dt = now - pv[0]
		k = 1.0 - math.exp(-dt / HEAD_VEL_S)  # body velocity smoothed over ~HEAD_VEL_S
		vx = (1.0 - k) * self._head_v[0] + k * (c[0] - pv[1][0]) / dt
		vy = (1.0 - k) * self._head_v[1] + k * (c[1] - pv[1][1]) / dt
		self._head_v = (vx, vy)
		sp = math.hypot(vx, vy)
		if sp * self.gsd > HEAD_RUN_MM_S:
			n = math.hypot(a[0] - b[0], a[1] - b[1]) or 1.0
			ev += 0.6 * (vx * (a[0] - b[0]) + vy * (a[1] - b[1])) / (sp * n)  # running toward a
		acc = min(HEAD_KEEP, self._head_acc + ev * dt / HEAD_FLIP_S)
		if acc < -HEAD_KEEP:
			acc = HEAD_KEEP  # flipped: b is the head from now on, fully believed
			self._head_acc = -acc
			return -1.0
		self._head_acc = acc
		return 1.0

	def _learn_sign(self, diff, hit) -> None:
		"""Count which way the ferret and the ball differ from the floor; once the ferret is
		one way (≥ 95% of its changed pixels) and enough of the ball the other (≥ 20% of its
		disc), split by sign."""
		import numpy as np

		t = self.thresh
		if self._animal is not None and self.split is None:
			d = diff[self._animal]
			self._fsign += np.array([np.mean(d > t), np.mean(d < -t), 1.0])
		if hit is not None and (self.ferret_prior is None or math.hypot(hit[0] - self.ferret_prior[0], hit[1] - self.ferret_prior[1]) > 3 * self.r_px):
			disc = np.zeros(diff.shape, bool)
			_clear_disc(disc, hit[0], hit[1], self.r_px, value=True)
			d = diff[disc]
			self._bsign += np.array([np.mean(d > t), np.mean(d < -t), 1.0])
		self._decide_split()

	def _decide_split(self) -> None:
		f, b = self._fsign, self._bsign
		if self.split is not None or f[2] < SIGN_FRAMES or b[2] < SIGN_FRAMES:
			return
		# Why of the changed pixels: the ferret's body includes the dilation rim, which is
		# neither (86% darker + 1% brighter on the rig's sable ferret).
		fd = f[1] / max(f[0] + f[1], 1e-9)
		bb, bd = b[0] / b[2], b[1] / b[2]
		if fd >= 0.95 and bb >= 0.2:
			self.split, self.ball_share = -1, bb
		elif fd <= 0.05 and bd >= 0.2:
			self.split, self.ball_share = 1, bd

	def _ferret_body(self, mask):
		import cv2
		import numpy as np

		# Why a 5×5 dilation: stripes that match the fur cut the ferret into pieces.
		grown = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
		n, labels, stats, cent = cv2.connectedComponentsWithStats(grown, connectivity=8)
		big = [i for i in range(1, n) if stats[i][cv2.CC_STAT_AREA] >= self.ferret_min_px]
		if not big:
			return None
		pick = max(big, key=lambda i: stats[i][cv2.CC_STAT_AREA])
		pr = self.ferret_prior
		if pr is not None:
			near = min(big, key=lambda i: math.hypot(cent[i][0] - pr[0], cent[i][1] - pr[1]))
			if math.hypot(cent[near][0] - pr[0], cent[near][1] - pr[1]) <= self.ferret_gate_px:
				pick = near
		self.ferret_prior = (float(cent[pick][0]), float(cent[pick][1]))
		return labels == pick
