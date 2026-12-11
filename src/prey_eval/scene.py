"""Dry-run camera: renders the striped arena floor, the toy and the simulated Sphero.

Why render pixels instead of handing the tracker a position: the dry run must exercise the
real AnimalDetector, including the stripe snapping and the ignore disc round the toy, so a
dry run fails the way the rig would.
"""

from __future__ import annotations

import math

from basler.types import CameraFov, CameraFrame
from characterize.synthetic import _ellipse


# Why: the rig's local floor reads ~99–157 grey around the ball (overhead frame, Dec 2026).
def striped_floor(fov: CameraFov, pitch_mm: float = 52.0, dark: int = 100, light: int = 157,
		noise: float = 2.0, seed: int = 0):
	"""Mono8 floor with vertical stripes (one dark + one light band per pitch)."""
	import numpy as np

	xs = (np.arange(fov.width_px) + 0.5) * fov.gsd_mm_per_px
	row = np.where(np.floor(xs / (pitch_mm / 2)) % 2 == 0, dark, light).astype(np.float32)
	img = np.repeat(row[None, :], fov.height_px, axis=0)
	img += np.random.default_rng(seed).normal(0, noise, img.shape)
	return img.clip(0, 255).astype(np.uint8)


class SpheroSceneGrabber:
	"""AceGrabber for the dry run, on the dry run's virtual clock."""

	backend = "synthetic"
	model = "sphero-dry-run"
	serial = ""

	def __init__(self, fov: CameraFov, fps: float, clock, sphero, toy_at, *, capture_s: float = 0.0078,
			sphero_level: int = 30, toy_level: int = 200, toy_diameter_mm: float = 51.6,
			stripe_pitch_mm: float = 52.0, seed: int = 0) -> None:
		self._fov, self.fps, self._clock = fov, fps, clock
		self._sphero, self._toy_at = sphero, toy_at
		self.capture_s = capture_s
		self.sphero_level, self.toy_level, self.toy_r = sphero_level, toy_level, toy_diameter_mm / 2
		self._bg = striped_floor(fov, stripe_pitch_mm, seed=seed)
		self._on = False
		self._index = 0
		self._next = 0.0
		self.timeout_ms = 0

	def open(self) -> None:
		return

	def configure(self) -> None:
		return

	def fov(self) -> CameraFov:
		return self._fov

	def start_grabbing(self) -> None:
		self._on = True

	def stop_grabbing(self) -> None:
		self._on = False

	def close(self) -> None:
		self._on = False

	def retrieve_frame(self) -> CameraFrame | None:
		t = self._clock()
		if not self._on or t < self._next:
			return None
		self._next = max(self._next + 1.0 / self.fps, t)
		self._index += 1
		img = self.render(t - self.capture_s)
		ns = int(t * 1e9)
		return CameraFrame(frame_index=self._index, camera_ts_ns=ns, host_time_ns=ns,
			width_px=self._fov.width_px, height_px=self._fov.height_px, pixels=img.tobytes(), grab_ok=True,
			camera_block_id=self._index)

	def render(self, t_exposure: float):
		g = self._fov.gsd_mm_per_px
		img = self._bg.copy()
		tx, ty = self._toy_at(t_exposure)
		# Why: the toy wobbles ±3 mm at ~8 Hz on its magnet (measured 2–4 mm at 7–9 Hz).
		tx += 3.0 * math.sin(2 * math.pi * 8.0 * t_exposure)
		_ellipse(img, tx / g, ty / g, self.toy_r / g, self.toy_r / g, 0.0, self.toy_level)
		if getattr(self._sphero, "present", True):
			sx, sy = self._sphero.at(t_exposure)
			r = self._sphero.caps.diameter_mm / 2 / g
			_ellipse(img, sx / g, sy / g, r, r, 0.0, self.sphero_level)
		return img
