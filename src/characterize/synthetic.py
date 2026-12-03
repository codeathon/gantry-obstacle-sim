"""Synthetic ferret with known parameters. Why: prove the analysis recovers
numbers we planted (accel, latency, lead) before trusting it on the real animal,
and let `characterize.run --sim` dry-run the whole rig without hardware.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass

from basler.types import CameraFov, CameraFrame


@dataclass
class FerretModel:
	"""Capabilities of the simulated pursuer. No defaults: build one with
	from_profile() (measured) or pass every number explicitly (tests that plant
	known values to check the analysis recovers them)."""

	vmax_mm_s: float
	amax_mm_s2: float
	reaction_s: float
	lead_s: float
	lunge_mm: float
	stalk_mm_s: float
	# Why: render geometry only (blob size for the tracker), not a capability.
	body_len_mm: float = 380.0
	body_w_mm: float = 90.0

	@classmethod
	def from_profile(cls, p) -> "FerretModel":
		"""Measured FerretProfile → model.

		Why the two zeros: reaction latency and pursuit lead were not measurable
		in the lab sessions (kits watched, then lunged). 0 s reaction and pure
		pursuit is the hardest adversary of that family, so the sim never
		flatters the keep-away policy.
		"""
		return cls(
			vmax_mm_s=p.peak_speed_mm_s,
			amax_mm_s2=p.max_accel_mm_s2,
			reaction_s=0.0,
			lead_s=0.0,
			lunge_mm=p.lunge_distance_mm,
			stalk_mm_s=p.speed_p95_mm_s if p.speed_p95_mm_s else p.max_speed_mm_s,
		)


class SyntheticFerret:
	"""Point-mass pursuer: delayed perception, lead targeting, accel-limited."""

	def __init__(self, model: FerretModel, x: float, y: float, w: float, h: float, seed: int = 0) -> None:
		self.m = model
		self.x, self.y, self.vx, self.vy = x, y, 0.0, 0.0
		self.w, self.h = w, h
		self._seen: deque[tuple[float, float, float, float, float]] = deque()
		self._rng = random.Random(seed)

	def observe(self, t: float, tx: float, ty: float, tvx: float, tvy: float) -> None:
		self._seen.append((t, tx, ty, tvx, tvy))
		while len(self._seen) > 2 and self._seen[1][0] <= t - self.m.reaction_s:
			self._seen.popleft()

	def step(self, t: float, dt: float) -> None:
		if not self._seen:
			return
		# Why: the newest toy state older than the reaction delay is what it "sees".
		_, tx, ty, tvx, tvy = self._seen[0]
		gx, gy = tx + tvx * self.m.lead_s, ty + tvy * self.m.lead_s
		dx, dy = gx - self.x, gy - self.y
		d = math.hypot(dx, dy) or 1.0
		want = self.m.vmax_mm_s if math.hypot(tx - self.x, ty - self.y) < self.m.lunge_mm else self.m.stalk_mm_s
		ex, ey = dx / d * want - self.vx, dy / d * want - self.vy
		e = math.hypot(ex, ey)
		a = self.m.amax_mm_s2 * dt
		if e > a:
			ex, ey = ex * a / e, ey * a / e
		self.vx += ex
		self.vy += ey
		self.x = min(max(self.x + self.vx * dt, 0.0), self.w)
		self.y = min(max(self.y + self.vy * dt, 0.0), self.h)

	@property
	def heading(self) -> float:
		return math.atan2(self.vy, self.vx) if math.hypot(self.vx, self.vy) > 20 else 0.0


def render(w_px: int, h_px: int, gsd: float, bg, ferret: SyntheticFerret, toy_mm: tuple[float, float]):
	"""Mono8 frame: static textured floor, bright toy disc, bright ferret ellipse."""
	import numpy as np

	img = bg.copy()
	_ellipse(img, toy_mm[0] / gsd, toy_mm[1] / gsd, 40 / gsd, 40 / gsd, 0.0, 230)
	_ellipse(
		img, ferret.x / gsd, ferret.y / gsd,
		ferret.m.body_len_mm / 2 / gsd, ferret.m.body_w_mm / 2 / gsd, ferret.heading, 200,
	)
	return np.ascontiguousarray(img)


def _ellipse(img, cx: float, cy: float, a: float, b: float, ang: float, val: int) -> None:
	import numpy as np

	try:
		import cv2

		# Why: 1/16 px fixed point keeps sub-pixel motion in the rendered centroid.
		sh = 4
		cv2.ellipse(img, (int(round(cx * 16)), int(round(cy * 16))), (int(round(a * 16)), int(round(b * 16))),
			math.degrees(ang), 0, 360, int(val), -1, cv2.LINE_AA, sh)
		return
	except ImportError:
		pass

	r = int(max(a, b)) + 2
	y0, y1 = max(0, int(cy) - r), min(img.shape[0], int(cy) + r + 1)
	x0, x1 = max(0, int(cx) - r), min(img.shape[1], int(cx) + r + 1)
	if y0 >= y1 or x0 >= x1:
		return
	yy, xx = np.mgrid[y0:y1, x0:x1]
	c, s = math.cos(ang), math.sin(ang)
	u = (xx - cx) * c + (yy - cy) * s
	v = -(xx - cx) * s + (yy - cy) * c
	inside = (u / max(a, 1e-3)) ** 2 + (v / max(b, 1e-3)) ** 2 <= 1.0
	img[y0:y1, x0:x1][inside] = val


class SyntheticAceGrabber:
	"""AceGrabber that renders the synthetic ferret chasing the real/sim toy.

	Why: exercises TapGrabber, FrameWriter, live detection and offline
	retracking end to end. toy_state() returns FOV mm and mm/s.
	"""

	backend = "synthetic"
	model = "synthetic"
	serial = ""

	def __init__(self, toy_state, fov: CameraFov, fps: float = 100.0,
			model: FerretModel | None = None, seed: int = 0) -> None:
		import numpy as np

		self._toy = toy_state
		self._fov = fov
		self.fps = fps
		self.timeout_ms = 0
		rng = np.random.default_rng(seed)
		self._bg = rng.normal(60, 4, (fov.height_px, fov.width_px)).clip(0, 255).astype(np.uint8)
		w, h = fov.width_mm, fov.height_mm
		if model is None:
			from characterize.profile import load_profile

			model = FerretModel.from_profile(load_profile(worst_case=True))
		self.ferret = SyntheticFerret(model, w * 0.2, h * 0.5, w, h, seed)
		self._on = False
		self._index = 0
		self._t_last: float | None = None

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
		if not self._on:
			return None
		now = time.perf_counter()
		if self._t_last is not None and now - self._t_last < 1.0 / self.fps:
			return None
		dt = min(0.05, (now - self._t_last) if self._t_last is not None else 1.0 / self.fps)
		self._t_last = now
		tx, ty, tvx, tvy = self._toy()
		self.ferret.observe(now, tx, ty, tvx, tvy)
		self.ferret.step(now, dt)
		self._index += 1
		img = render(self._fov.width_px, self._fov.height_px, self._fov.gsd_mm_per_px, self._bg, self.ferret, (tx, ty))
		ns = time.time_ns()
		return CameraFrame(
			frame_index=self._index, camera_ts_ns=ns, host_time_ns=ns,
			width_px=self._fov.width_px, height_px=self._fov.height_px,
			pixels=img.tobytes(), grab_ok=True,
		)


def simulate_tracks(model: FerretModel, toy_fn, duration_s: float, fps: float = 200.0,
		w: float = 1987.0, h: float = 1242.0, noise_mm: float = 0.5, seed: int = 0):
	"""Offline track pair at a fixed rate. toy_fn(t) → (x, y, vx, vy). Returns dict of lists."""
	rng = random.Random(seed)
	f = SyntheticFerret(model, w * 0.2, h * 0.5, w, h, seed)
	out = {k: [] for k in ("t", "x", "y", "toy_x", "toy_y", "true_vx", "true_vy")}
	dt = 1.0 / fps
	for i in range(int(duration_s * fps)):
		t = i * dt
		tx, ty, tvx, tvy = toy_fn(t)
		f.observe(t, tx, ty, tvx, tvy)
		f.step(t, dt)
		out["t"].append(t)
		out["x"].append(f.x + rng.gauss(0, noise_mm))
		out["y"].append(f.y + rng.gauss(0, noise_mm))
		out["toy_x"].append(tx)
		out["toy_y"].append(ty)
		out["true_vx"].append(f.vx)
		out["true_vy"].append(f.vy)
	return out


def write_session(base_dir, model: FerretModel, toy_fn, event_times, duration_s: float,
		fps: float = 200.0, gsd: float = 2.07, w_px: int = 960, h_px: int = 600,
		noise_mm: float = 0.0, seed: int = 0, protocol: str = "synthetic"):
	"""Render a complete session folder offline, in the exact on-disk format.

	Why: end-to-end check of retrack + analyze against planted numbers
	without waiting on real time or hardware. Frames are already 'binned'
	(video_bin=1, gsd = mm per stored pixel).
	"""
	import csv

	import numpy as np

	from characterize.recorder import TELEMETRY_COLUMNS, SessionRecorder

	rng = np.random.default_rng(seed)
	bg = rng.normal(60, 4, (h_px, w_px)).clip(0, 255).astype(np.uint8)
	w_mm, h_mm = w_px * gsd, h_px * gsd
	f = SyntheticFerret(model, w_mm * 0.2, h_mm * 0.5, w_mm, h_mm, seed)
	meta = {"protocols": [protocol], "gsd_mm_per_px": gsd, "video_bin": 1, "fps_nominal": fps,
		"camera_serial": "", "synthetic_ferret": model.__dict__, "video": "full"}
	rec = SessionRecorder(base_dir, protocol, meta)
	t0_ns = 1_700_000_000_000_000_000
	n = int(duration_s * fps)
	with open(rec.dir / "frames.u8", "wb") as raw, open(rec.dir / "frames.csv", "w", newline="") as fi:
		idx = csv.writer(fi)
		idx.writerow(["seq", "frame_index", "camera_ts_ns", "host_ns"])
		for i in range(n):
			t = i / fps
			tx, ty, tvx, tvy = toy_fn(t)
			f.observe(t, tx, ty, tvx, tvy)
			f.step(t, 1.0 / fps)
			img = render(w_px, h_px, gsd, bg, f, (tx, ty))
			if noise_mm:
				img = np.clip(img.astype(np.int16) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
			raw.write(img.tobytes())
			ns = t0_ns + int(t * 1e9)
			idx.writerow([i, i + 1, ns, ns])
			rec.telemetry(_tel_row(ns, i, tx, ty, tvx, tvy, gsd))
	for te in event_times:
		rec.event("protocol", "maneuver", {"kind": "reverse"}, t0_ns + int(te * 1e9))
	rec.close(video_frames=n, video_dropped=0, video_shape=[h_px, w_px])
	return rec.dir


def _tel_row(ns: int, i: int, tx, ty, tvx, tvy, gsd: float) -> dict:
	return {
		"host_ns": ns, "new_frame": 1, "frame_index": i + 1, "camera_ts_ns": ns,
		"trial_phase": "running", "toy_x_mm": tx, "toy_y_mm": ty,
		"toy_x_px": tx / gsd, "toy_y_px": ty / gsd, "toy_rail_x_mm": tx, "toy_rail_y_mm": ty,
		"toy_rail_vx": tvx, "toy_rail_vy": tvy, "cmd_vx": tvx, "cmd_vy": tvy,
		"reason": "synthetic", "segment": "synthetic", "ferret_valid": 0,
	}
