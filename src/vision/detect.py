"""Ferret blob in Ace pixels. Why: chase uses the animal, not the toy carriage."""

from __future__ import annotations

import math

from basler.types import CameraFrame
from vision.associator import Blob, ObjectAssociator, VisionPriors


TOY_FADE_FRAMES = 1150
PARK_FRAMES = 30  # toy still this many frames → its spot is learned into the background


class AnimalDetector:
	"""Foreground ferret centroid, ignoring a disc around the encoder prey."""

	def __init__(
		self,
		gsd_mm_per_px: float = 1.035,
		min_area: float = 200.0,
		# Why: carriage + nearby shadow; 80 mm missed the lab toy blob.
		exclude_mm: float = 150.0,
		warmup_frames: int = 30,
		associator: ObjectAssociator | None = None,
		lone_blob_is_toy: bool = True,
	) -> None:
		self._gsd = gsd_mm_per_px
		self._min_area = min_area
		self._exclude_px = exclude_mm / max(gsd_mm_per_px, 1e-6)
		self._warmup = warmup_frames
		# Why optional: the Sphero chase test can switch the rule off to measure the difference.
		self._lone_is_toy = lone_blob_is_toy
		# Why: the lone-blob rule only holds while the toy can be a blob at all. A toy parked
		# longer than the background takes to absorb it (lr 0.002/frame: a 200-grey step
		# falls below the 20-grey threshold in ln(10)/0.002 ≈ 1150 frames) is invisible, and
		# so is the ghost of where it parked before — a lone blob is then the animal.
		self._toy_fade_frames = TOY_FADE_FRAMES
		self._toy_last_px: tuple[float, float] | None = None
		self._toy_still = 0
		# Why: where the toy sat still (in the background), until it has left that spot.
		self._park_px: tuple[float, float] | None = None
		self._n = 0
		self._bg: object | None = None
		# Why: pylon-track associator needs the last ferret px as a prior.
		self._prior_px: tuple[float, float] | None = None
		self._associator = associator or ObjectAssociator(
			VisionPriors(ferret_area_px_min=min_area)
		)

	def update(
		self,
		frame: CameraFrame,
		prey_xy_mm: tuple[float, float] | None = None,
		prey_px: tuple[float, float] | None = None,
	) -> tuple[float, float] | None:
		# Why: sim already stamps ferret_x_px; live Ace only has Mono8 bytes.
		# prey_xy_mm is arena/FOV millimetres unless prey_px is already Ace pixels.
		if frame.pixels is None or not frame.grab_ok:
			return None
		self._n += 1
		img = _mono8(frame)
		if self._n <= self._warmup:
			self._learn(frame, img, 0.01)
			return None
		if prey_px is None and prey_xy_mm is not None:
			prey_px = (prey_xy_mm[0] / self._gsd, prey_xy_mm[1] / self._gsd)
		if self._n == self._warmup + 1 and prey_px is not None:
			self._park_px = prey_px  # Why: the warm-up background holds the toy here
		self._note_toy(prey_px)
		self._clear_park(img, prey_px)
		hit = self._centroid(frame, img, prey_px)
		# Why: pylon-track MOG2 keeps learning after warmup (lr 0.002).
		self._learn(frame, img, 0.002)
		self._prior_px = hit
		return hit

	def _note_toy(self, prey_px: tuple[float, float] | None) -> None:
		last = self._toy_last_px
		# Why a first sighting counts as moved: the toy may have just come into view (a blob);
		# a toy parked since start is accepted as faded once the fade time has passed.
		moved = last is None or prey_px is None or abs(prey_px[0] - last[0]) + abs(prey_px[1] - last[1]) > 2.0
		# Why: the warm-up background holds the toy where it started; any long stop also
		# gets learned in. Either leaves a toy-sized ghost once the toy goes.
		if last is not None and moved and self._toy_still >= PARK_FRAMES:
			self._park_px = last
		if moved:
			self._toy_still = 0
		else:
			self._toy_still += 1
		self._toy_last_px = prey_px

	def _clear_park(self, img, prey_px) -> None:
		"""Once the toy is clear of its old spot, learn that spot into the background now.

		Why: with lr 0.002/frame the ghost lasts ~1150 frames: 7 s at 169 fps, but 80 s at
		the 14 fps the rig loop ran at, and the chase policy spent a whole Sphero run
		(3 Dec 2026) fleeing a ferret that was this ghost. Pixels near the current ferret
		track are kept unless that track is on the ghost itself.
		"""
		park = self._park_px
		if park is None or prey_px is None or img is None or getattr(self._bg, "shape", None) != img.shape:
			return
		r = self._exclude_px
		if math.hypot(prey_px[0] - park[0], prey_px[1] - park[1]) < 2.0 * r:
			return
		import numpy as np

		h, w = img.shape
		yy, xx = np.ogrid[:h, :w]
		disc = (xx - park[0]) ** 2 + (yy - park[1]) ** 2 <= r * r
		pr = self._prior_px
		if pr is not None and math.hypot(pr[0] - park[0], pr[1] - park[1]) > 0.5 * r:
			keep = 80.0 / max(self._gsd, 1e-6)
			disc &= (xx - pr[0]) ** 2 + (yy - pr[1]) ** 2 > keep * keep
		self._bg[disc] = img[disc]
		self._park_px = None
		if pr is not None and math.hypot(pr[0] - park[0], pr[1] - park[1]) <= 0.5 * r:
			self._prior_px = None

	def _toy_may_show(self) -> bool:
		return self._toy_still < self._toy_fade_frames

	def _learn(self, frame: CameraFrame, img, lr: float) -> None:
		if img is not None:
			self._bg = _blend_bg(self._bg, img, lr)
			return
		if self._bg is None:
			self._bg = bytes(frame.pixels)

	def _centroid(
		self, frame: CameraFrame, img, prey_px: tuple[float, float] | None
	) -> tuple[float, float] | None:
		if img is not None:
			return _numpy_ferret(
				img, self._bg, prey_px, self._exclude_px, self._min_area,
				self._associator, self._prior_px, self._lone_is_toy and self._toy_may_show(),
			)
		return _bytes_centroid(
			bytes(frame.pixels),
			frame.width_px,
			frame.height_px,
			self._bg if isinstance(self._bg, (bytes, bytearray)) else None,
			prey_px,
			self._exclude_px,
			int(self._min_area),
		)


def _mono8(frame: CameraFrame):
	try:
		import numpy as np
	except ImportError:
		return None
	buf = frame.pixels
	if buf is None:
		return None
	try:
		# Why: nested Python loops cannot keep 1920×1200 at Ace fps.
		return np.frombuffer(buf, dtype=np.uint8).reshape(frame.height_px, frame.width_px)
	except ValueError:
		return None


def _blend_bg(bg, img, lr: float):
	import numpy as np

	cur = img.astype(np.float32) if hasattr(img, "astype") else np.asarray(img, np.float32)
	if bg is None or not hasattr(bg, "dtype"):
		return cur
	# Why: pylon-track MOG2 apply(lr) — 0.01 warmup / 0.002 live.
	return (1.0 - lr) * bg + lr * cur


def _numpy_ferret(img, bg, prey_px, exclude_px: float, min_area: float, associator, prior_px,
		lone_is_toy: bool = True):
	import numpy as np

	if bg is None:
		return None
	bg_f = bg if getattr(bg, "dtype", None) is not None else np.asarray(bg, dtype=np.float32)
	mask = np.abs(img.astype(np.float32) - bg_f) > 20.0
	blobs = _numpy_blobs(mask, min_area)
	# Why: one FOV blob with the encoder in-frame is the toy, not a ferret.
	blobs = _drop_toy(blobs, prey_px, img.shape[1], img.shape[0], exclude_px, lone_is_toy)
	picked = associator.pick_ferret(blobs, prior_px)
	if picked is None:
		return None
	return picked.x_px, picked.y_px


def _drop_toy(
	blobs: list[Blob],
	prey_px: tuple[float, float] | None,
	width: int,
	height: int,
	exclude_px: float,
	lone_is_toy: bool = True,
) -> list[Blob]:
	if prey_px is None or not blobs:
		return blobs
	# Why: Charuco tilt can park the encoder a few px outside the raster.
	pad = max(exclude_px, 80.0)
	in_frame = -pad <= prey_px[0] < width + pad and -pad <= prey_px[1] < height + pad
	if lone_is_toy and in_frame and len(blobs) == 1:
		return []
	r2 = exclude_px * exclude_px
	return [
		b for b in blobs
		if (b.x_px - prey_px[0]) ** 2 + (b.y_px - prey_px[1]) ** 2 > r2
	]


def _numpy_blobs(mask, min_area: float, max_span_px: float = 600.0) -> list[Blob]:
	import numpy as np

	# Why: 4× downsample keeps CC cheap at 1920×1200 without OpenCV.
	step = 4 if mask.shape[0] * mask.shape[1] > 64 * 64 else 1
	small = mask[::step, ::step]
	fast = _cv_blobs(small, step, min_area, max_span_px)
	if fast is not None:
		return fast
	h, w = small.shape
	seen = np.zeros((h, w), dtype=np.uint8)
	blobs: list[Blob] = []
	for y in range(h):
		for x in range(w):
			if not small[y, x] or seen[y, x]:
				continue
			blob, span = _flood(small, seen, y, x, step)
			# Why: the moving XXY crossbar is longer than a ferret.
			if blob.area_px >= min_area and span <= max_span_px:
				blobs.append(blob)
	return blobs


def _cv_blobs(small, step: int, min_area: float, max_span_px: float) -> list[Blob] | None:
	"""Same blobs as the flood fill below (4-connected, same area/centroid/span), via OpenCV.

	Why: the pure-Python flood fill took ~150 ms a frame on the rig's noisy striped floor
	(3 Dec 2026), holding the whole chase loop to ~6 of the camera's 169 frames/s.
	"""
	try:
		import cv2
		import numpy as np
	except ImportError:
		return None
	n, _, stats, cent = cv2.connectedComponentsWithStats(np.ascontiguousarray(small, dtype=np.uint8), connectivity=4)
	out: list[Blob] = []
	for i in range(1, n):
		area = float(stats[i, cv2.CC_STAT_AREA] * step * step)
		span = (max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) - 1) * step
		if area >= min_area and span <= max_span_px:
			out.append(Blob(float(cent[i][0]) * step, float(cent[i][1]) * step, area))
	return out


def _flood(small, seen, y0: int, x0: int, step: int) -> tuple[Blob, float]:
	h, w = small.shape
	stack = [(y0, x0)]
	seen[y0, x0] = 1
	sx = sy = n = 0
	xmin = xmax = x0
	ymin = ymax = y0
	while stack:
		cy, cx = stack.pop()
		sx += cx
		sy += cy
		n += 1
		xmin, xmax = min(xmin, cx), max(xmax, cx)
		ymin, ymax = min(ymin, cy), max(ymax, cy)
		for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
			ny, nx = cy + dy, cx + dx
			if 0 <= ny < h and 0 <= nx < w and small[ny, nx] and not seen[ny, nx]:
				seen[ny, nx] = 1
				stack.append((ny, nx))
	span = max(xmax - xmin, ymax - ymin) * step
	return Blob((sx / n) * step, (sy / n) * step, float(n * step * step)), span


def _away_from_prey(shape, prey_px, exclude_px: float):
	import numpy as np

	yy, xx = np.ogrid[: shape[0], : shape[1]]
	r2 = exclude_px * exclude_px
	return (xx - prey_px[0]) ** 2 + (yy - prey_px[1]) ** 2 > r2


def _bytes_centroid(
	pixels: bytes,
	width: int,
	height: int,
	bg: bytes | None,
	prey_px: tuple[float, float] | None,
	exclude_px: float,
	min_area: int,
) -> tuple[float, float] | None:
	# Why: unit tests stay numpy-free; live 1920×1200 uses numpy above.
	if bg is None or len(bg) != len(pixels):
		return None
	sx = sy = n = 0
	r2 = exclude_px * exclude_px
	for y in range(height):
		row = y * width
		for x in range(width):
			i = row + x
			if abs(pixels[i] - bg[i]) <= 20:
				continue
			if prey_px is not None:
				dx = x - prey_px[0]
				dy = y - prey_px[1]
				if dx * dx + dy * dy <= r2:
					continue
			sx += x
			sy += y
			n += 1
	if n < min_area:
		return None
	return sx / n, sy / n
