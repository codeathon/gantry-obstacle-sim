"""AnimalDetector: ferret blob in Mono8, toy discarded via encoder XY."""

from __future__ import annotations

import time

from basler.types import CameraFrame
from vision.detect import AnimalDetector, _bytes_centroid
from vision.pipeline import TrackingPipeline
from vision.tracking_frame import TrialPhase


def _frame(w: int, h: int, pixels: bytes | bytearray, idx: int = 1) -> CameraFrame:
	return CameraFrame(
		frame_index=idx,
		host_time_ns=time.time_ns(),
		width_px=w,
		height_px=h,
		pixels=bytes(pixels),
		grab_ok=True,
	)


def _paint(buf: bytearray, w: int, x0: int, y0: int, x1: int, y1: int, v: int = 255) -> None:
	for y in range(y0, y1):
		for x in range(x0, x1):
			buf[y * w + x] = v


def _tiny_detector() -> AnimalDetector:
	# Why: 32×32 tests need a tiny exclude disc and one warmup frame.
	return AnimalDetector(gsd_mm_per_px=1.0, min_area=4.0, exclude_mm=8.0, warmup_frames=1)


def test_warmup_returns_none() -> None:
	det = _tiny_detector()
	bg = bytearray(32 * 32)
	assert det.update(_frame(32, 32, bg)) is None


def test_blob_centroid_after_warmup() -> None:
	det = _tiny_detector()
	bg = bytearray(32 * 32)
	det.update(_frame(32, 32, bg, idx=1))
	img = bytearray(32 * 32)
	_paint(img, 32, 4, 14, 9, 19)
	xy = det.update(_frame(32, 32, img, idx=2))
	assert xy is not None
	assert abs(xy[0] - 6.0) < 0.1
	assert abs(xy[1] - 16.0) < 0.1


def test_toy_blob_near_encoder_is_ignored() -> None:
	# Why: ferret and toy can both be in the Ace FOV; chase wants the animal.
	det = _tiny_detector()
	bg = bytearray(32 * 32)
	det.update(_frame(32, 32, bg, idx=1))
	img = bytearray(32 * 32)
	_paint(img, 32, 18, 14, 23, 19)
	assert det.update(_frame(32, 32, img, idx=2), prey_xy_mm=(20.0, 16.0)) is None


def test_lone_blob_in_frame_with_encoder_is_toy() -> None:
	# Why: empty arena except the carriage — do not invent a ferret.
	det = _tiny_detector()
	bg = bytearray(32 * 32)
	det.update(_frame(32, 32, bg, idx=1))
	img = bytearray(32 * 32)
	_paint(img, 32, 4, 14, 9, 19)
	assert det.update(_frame(32, 32, img, idx=2), prey_xy_mm=(20.0, 16.0)) is None


def test_ferret_far_from_encoder_is_kept() -> None:
	det = _tiny_detector()
	bg = bytearray(32 * 32)
	det.update(_frame(32, 32, bg, idx=1))
	img = bytearray(32 * 32)
	_paint(img, 32, 4, 14, 9, 19)
	_paint(img, 32, 18, 14, 23, 19)
	xy = det.update(_frame(32, 32, img, idx=2), prey_xy_mm=(20.0, 16.0))
	assert xy is not None
	assert abs(xy[0] - 6.0) < 1.0


def test_pipeline_maps_blob_px_times_gsd() -> None:
	# Why: live Ace has Mono8 only; ferret_x_px is the sim pointer path.
	gsd = 1.035
	pipe = TrackingPipeline(
		gsd_mm_per_px=gsd,
		detector=AnimalDetector(gsd, min_area=4.0, exclude_mm=8.0, warmup_frames=1),
	)
	bg = bytearray(32 * 32)
	pipe.process(_frame(32, 32, bg, idx=1), TrialPhase.running)
	img = bytearray(32 * 32)
	_paint(img, 32, 4, 14, 9, 19)
	scene = pipe.process(_frame(32, 32, img, idx=2), TrialPhase.running)
	assert scene.ferret.valid
	assert abs(scene.ferret.x_px - 6.0) < 0.1
	assert abs(scene.ferret.x_mm - 6.0 * gsd) < 1e-6


def test_good_empty_frame_does_not_coast_a_ghost() -> None:
	# Why: toy-only Ace frames are valid grabs; coasting would keep a fake ferret.
	pipe = TrackingPipeline(
		gsd_mm_per_px=1.0,
		detector=AnimalDetector(1.0, min_area=4.0, exclude_mm=8.0, warmup_frames=1),
	)
	bg = bytearray(32 * 32)
	pipe.process(_frame(32, 32, bg, idx=1), TrialPhase.running)
	img = bytearray(32 * 32)
	_paint(img, 32, 4, 14, 9, 19)
	hit = pipe.process(_frame(32, 32, img, idx=2), TrialPhase.running)
	assert hit.ferret.valid
	empty = pipe.process(
		_frame(32, 32, bg, idx=3), TrialPhase.running, prey_xy_mm=(20.0, 16.0)
	)
	assert not empty.ferret.valid


def test_long_span_beam_is_not_a_ferret() -> None:
	# Why: the moving XXY crossbar is a long foreground streak, not an animal.
	from vision.detect import _numpy_blobs

	import numpy as np

	mask = np.zeros((16, 16), dtype=bool)
	mask[7, :] = True
	assert _numpy_blobs(mask, min_area=4.0, max_span_px=8.0) == []


def test_bytes_centroid_fallback() -> None:
	# Why: CI can stay numpy-free; live 1920×1200 uses the numpy path.
	w, h = 8, 8
	bg = bytes(w * h)
	img = bytearray(w * h)
	_paint(img, w, 2, 2, 5, 5)
	xy = _bytes_centroid(bytes(img), w, h, bg, None, 1.0, 4)
	assert xy is not None
	assert abs(xy[0] - 3.0) < 0.1
	assert abs(xy[1] - 3.0) < 0.1


def test_lone_blob_is_the_animal_once_the_parked_toy_has_faded() -> None:
	# Why: a toy parked longer than the background takes to absorb it is not a blob, so the
	# only blob left is the animal (it was dropped forever before).
	import vision.detect as d

	det = _tiny_detector()
	det._toy_fade_frames = 5
	det.update(_frame(32, 32, bytearray(32 * 32), idx=1))
	img = bytearray(32 * 32)
	_paint(img, 32, 4, 14, 9, 19)
	got = [det.update(_frame(32, 32, img, idx=i), prey_xy_mm=(20.0, 16.0)) for i in range(2, 9)]
	assert got[0] is None and got[-1] is not None
	assert d.TOY_FADE_FRAMES > 1000


def test_toy_start_spot_ghost_is_cleared_once_toy_leaves() -> None:
	"""The warm-up background holds the parked toy; after it drives off, its bare spot must
	not be reported as the ferret (3 Dec 2026 Sphero run: the policy fled that ghost)."""
	w, h = 400, 300
	floor = bytearray([100] * (w * h))
	parked = bytearray(floor)
	_paint(parked, w, 90, 90, 130, 130, 220)  # toy at (110, 110) px
	det = AnimalDetector(gsd_mm_per_px=1.0, min_area=200.0, exclude_mm=60.0, warmup_frames=5,
		lone_blob_is_toy=False)
	for i in range(6):
		det.update(_frame(w, h, parked, i), prey_px=(110.0, 110.0))
	# Toy drives to (330, 230): the start spot now reads as a toy-sized blob.
	moved = bytearray(floor)
	_paint(moved, w, 310, 210, 350, 250, 220)
	hit = None
	for i in range(6, 10):
		hit = det.update(_frame(w, h, moved, i), prey_px=(330.0, 230.0))
	assert hit is None, hit
