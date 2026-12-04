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

	def update(self, frame: CameraFrame, toy_mm: tuple[float, float], toy_r_mm: float):
		"""Ball centre in arena mm, or None."""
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
		# Why: ball touching the toy merges into one blob whose remains sit just outside the
		# cleared disc; call that lost (the session backs off) rather than a position.
		blobs = [b for b in _blobs(mask) if math.hypot(b[0] - tx, b[1] - ty) > tr + 0.5 * self.r_px]
		hit = self._pick(blobs)
		self._learn_around(img, hit)
		self.prior = hit
		if hit is None:
			return None
		return self.px_to_mm(hit[0] * self.step, hit[1] * self.step)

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

	def _pick(self, blobs):
		ok = [b for b in blobs if 0.3 * self.area <= b[2] <= 3.5 * self.area]
		if not ok:
			return None
		if self.prior is not None:
			near = min(ok, key=lambda b: math.hypot(b[0] - self.prior[0], b[1] - self.prior[1]))
			if math.hypot(near[0] - self.prior[0], near[1] - self.prior[1]) <= self.gate_px:
				return near[0], near[1]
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
		if hit is not None:
			import numpy as np

			keep = np.zeros(img.shape, bool)
			_clear_disc(keep, hit[0], hit[1], 1.6 * self.r_px, value=True)
			upd[keep] = self.bg[keep]
		self.bg = upd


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
