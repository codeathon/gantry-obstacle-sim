"""Rig for prey mode — the real ferret chases the Sphero: camera + ball, no gantry.

Why no gantry and no Experiment: in prey mode the ball is the toy; the gantry stays off
(its toy taken out of the arena) so nothing else moves on the floor. Ball and ferret both
come from prey_eval.ball_tracker.SceneTracker; the TrackingPipeline is kept only for its
pixel ↔ arena-mm map (the rig's ground calibration). The dry run renders a simulated ferret
chasing a simulated Sphero, so the tracker runs on pixels as on the rig.
"""

from __future__ import annotations

import math

import dataclasses
import os
from dataclasses import dataclass, field

from prey_eval.ball_tracker import FrameTap
from prey_eval.rig import RIG_CAMERA_SERIAL, RigOptions, VirtualClock, WallClock, _dry_fov, _walls
from prey_eval.scene import SpheroSceneGrabber
from simulation.config import SimConfig, load_sim_config
from sphero.protocol import caps_for
from sphero.walls import Box
from vision.pipeline import TrackingPipeline


@dataclass
class PreyRig:
	tap: FrameTap
	pipeline: TrackingPipeline
	sphero: object
	cfg: SimConfig
	walls: Box
	dry_run: bool
	clock: object
	meta: dict = field(default_factory=dict)
	sim_sphero: object | None = None
	sim_ferret: object | None = None

	def now(self) -> float:
		return self.clock.now()

	def advance(self, dt: float) -> None:
		self.clock.advance(dt)

	def start(self) -> None:
		for step in (self.tap.open, self.tap.configure, self.tap.start_grabbing):
			step()
		got = getattr(self.tap, "resulting_fps", None)
		if got:
			self.meta["camera_fps_reported"] = round(got, 2)

	def shutdown(self) -> None:
		self.tap.close()


class PreySceneGrabber(SpheroSceneGrabber):
	"""Dry-run camera: striped floor, the simulated Sphero and the simulated ferret."""

	def __init__(self, fov, fps, clock, sphero, ferret, *, ferret_level: int = 215, **kw) -> None:
		super().__init__(fov, fps, clock, sphero, lambda t: (0.0, 0.0), **kw)
		self._ferret, self.ferret_level = ferret, ferret_level

	def render(self, t_exposure: float):
		from characterize.synthetic import _ellipse

		g = self._fov.gsd_mm_per_px
		img = self._bg.copy()
		f = self._ferret
		if f.present:
			x, y, h = f.at(t_exposure)
			_ellipse(img, x / g, y / g, f.length / 2 / g, f.width / 2 / g, h, self.ferret_level)
			# Why a tail: the tracker finds the head as the thicker end (dry runs exercise it).
			tl = 0.5 * f.length
			tx, ty = x - math.cos(h) * (f.length + tl) / 2 * 0.95, y - math.sin(h) * (f.length + tl) / 2 * 0.95
			_ellipse(img, tx / g, ty / g, tl / 2 / g, 0.18 * f.width / g, h, self.ferret_level)
		if getattr(self._sphero, "present", True):
			sx, sy = self._sphero.at(t_exposure)
			r = self._sphero.caps.diameter_mm / 2 / g
			_ellipse(img, sx / g, sy / g, r, r, 0.0, self.sphero_level)
		return img


def _pipeline(gsd: float, fps: float, ground=None) -> TrackingPipeline:
	"""Only for px ↔ mm (see the module docstring)."""
	return TrackingPipeline(gsd, fps, ground=ground)


def build_prey_dry_rig(opts: RigOptions, ferret_model) -> PreyRig:
	from prey_eval.sim_ferret import SimulatedFerret
	from sphero.sim import SimulatedSphero

	cfg = load_sim_config()
	fov = _dry_fov(opts)
	w, h = fov.width_mm, fov.height_mm
	clock = VirtualClock()
	ball = SimulatedSphero(caps_for(opts.sphero_model), w * 0.5, h * 0.5, seed=opts.seed,
		ble_latency_s=opts.ble_latency_s, floor_mm=(0.0, 0.0, w, h))
	ferret = SimulatedFerret(ferret_model, ball, w * 0.15, h * 0.2, (40.0, 40.0, w - 40.0, h - 40.0), seed=opts.seed)
	clock.sims += [ball, ferret]
	cam = FrameTap(PreySceneGrabber(fov, opts.fps, clock.now, ball, ferret, sphero_level=opts.sphero_level,
		capture_s=(cfg.latency.capture_ms if cfg.latency else 7.8) * 1e-3, seed=opts.seed))
	meta = {"camera": "dry-run render", "fov_mm": [w, h], "gsd_mm_per_px": fov.gsd_mm_per_px, "fps": opts.fps,
		"sphero_true_aim_deg": ball.aim_deg}
	return PreyRig(cam, _pipeline(fov.gsd_mm_per_px, opts.fps), ball, cfg, _walls(opts, w, h), True, clock, meta,
		sim_sphero=ball, sim_ferret=ferret)


def build_prey_live_rig(opts: RigOptions) -> PreyRig:
	# Why: a run on a silent stub camera would score fiction.
	for k in ("PREY_ACE", "PREY_ACE_REQUIRE"):
		os.environ.setdefault(k, "1")
	os.environ.setdefault("PYLON_SERIAL", opts.serial or RIG_CAMERA_SERIAL)
	from basler.factory import open_grabber
	from basler.load import load_camera_config
	from sphero.real import Spherov2Driver
	from vision.ground_calib import ground_cam_for_serial

	cfg = load_sim_config()
	settings = dataclasses.replace(load_camera_config(), exposure_time_us=opts.exposure_us,
		gain_db=opts.gain_db, frame_rate_fps=opts.fps)
	ground = ground_cam_for_serial(opts.serial)
	if ground is None:
		raise SystemExit(f"no ground calibration for camera {opts.serial} in config/camera_calibration.toml")
	meta = {"camera": opts.serial, "fov_mm": [ground.width_mm, ground.height_mm], "gsd_mm_per_px": ground.gsd_mm_per_px,
		"fps": opts.fps, "exposure_us": opts.exposure_us}
	return PreyRig(FrameTap(open_grabber(settings)), _pipeline(ground.gsd_mm_per_px, opts.fps, ground),
		Spherov2Driver(opts.sphero_name), cfg, _walls(opts, ground.width_mm, ground.height_mm), False, WallClock(), meta)
