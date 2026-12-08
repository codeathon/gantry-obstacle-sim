"""The chase stack with a Sphero as the ferret: live (Ace + X-MCC + BLE) or dry run.

Both build the same Experiment (TrackingPipeline → EngagePolicy → ChaseController → gantry),
so the dry run exercises the code the rig runs; only the camera, gantry and ball differ.
"""

from __future__ import annotations

import dataclasses
import os
import time
from collections import deque
from dataclasses import dataclass, field

from basler.types import CameraFov
from chase.engage import EngagePolicy
from experiment.orchestrator import Experiment
from prey_eval.ball_tracker import FrameTap
from simulation.config import SimConfig, load_sim_config
from sphero.protocol import caps_for
from sphero.walls import Box, inset
from vision.detect import AnimalDetector
from vision.ground_calib import ground_cam_for_serial
from vision.pipeline import TrackingPipeline

RIG_CAMERA_SERIAL = "24676894"  # acA1300-200um, overhead


@dataclass
class RigOptions:
	dry_run: bool = False
	sphero_name: str | None = None
	sphero_model: str = "mini"  # dry run only; the real one reports its model (rig: a Mini)
	serial: str = RIG_CAMERA_SERIAL
	exposure_us: float = 2000.0  # Why: what config/loop_latency.json was measured at
	gain_db: float = 6.0
	fps: float = 200.0  # Why: the acA1300-200um runs ~203 fps at full frame, 2 ms exposure
	render_width_px: int = 640
	seed: int = 0
	arena_mm: Box | None = None  # soft-wall box for the Sphero centre; default FOV − margin
	wall_margin_mm: float = 80.0
	sphero_level: int = 30  # dry run: grey level of the ball (rig Mini body ~27–33)
	ble_latency_s: tuple[float, float] = (0.03, 0.08)
	tick_s: float = 0.001
	# Why: AnimalDetector's default drops a lone blob as the toy; False measures the stack
	# without that rule (see sphero.check.LONE_ADVICE).
	lone_blob_is_toy: bool = True
	# Test-only: the stack's ignore disc round the toy (production: SimConfig.ferret_exclude_mm,
	# 150 mm, which hides a 42 mm Mini at catch range). None = production value.
	stack_exclude_mm: float | None = None


@dataclass
class Rig:
	exp: Experiment
	sphero: object
	policy: EngagePolicy
	cfg: SimConfig
	walls: Box
	dry_run: bool
	clock: object
	meta: dict = field(default_factory=dict)
	sim_sphero: object | None = None
	tap: FrameTap | None = None  # last camera frame, for the test's own ball tracker

	def now(self) -> float:
		return self.clock.now()

	def advance(self, dt: float) -> None:
		self.clock.advance(dt)

	def poll_time(self, t: float) -> float | None:
		# Why: the dry run's frames and decisions run on the virtual clock.
		return t if self.dry_run else None


class WallClock:
	def now(self) -> float:
		return time.time_ns() * 1e-9

	def advance(self, dt: float) -> None:
		time.sleep(dt)


class VirtualClock:
	"""Dry-run time; stepping it steps the simulated Sphero and gantry."""

	def __init__(self, t0: float = 1000.0) -> None:
		self.t = t0
		self.sims: list = []
		self.gantry = None
		self.toy_hist: deque = deque(maxlen=4000)

	def now(self) -> float:
		return self.t

	def advance(self, dt: float) -> None:
		self.t += dt
		for s in self.sims:
			s.step(dt, self.t)
		if self.gantry is not None:
			self.gantry.step(dt, self.t)
			self.toy_hist.append((self.t, *self.gantry.get_xy()))

	def toy_at(self, t: float) -> tuple[float, float]:
		for ht, x, y in reversed(self.toy_hist):
			if ht <= t:
				return x, y
		return self.toy_hist[0][1:] if self.toy_hist else self.gantry.get_xy()


def _policy(cfg: SimConfig, seed: int) -> EngagePolicy:
	if cfg.engage is None:
		raise SystemExit("config/sim.json chase_policy.kind must be \"engage\" for this test")
	return EngagePolicy(dataclasses.replace(cfg.engage, seed=seed))


def _pipeline(opts: RigOptions, cfg: SimConfig, gsd: float, ground=None) -> TrackingPipeline:
	ex = opts.stack_exclude_mm or cfg.ferret_exclude_mm
	det = AnimalDetector(gsd_mm_per_px=gsd, lone_blob_is_toy=opts.lone_blob_is_toy, **({"exclude_mm": ex} if ex else {}))
	return TrackingPipeline(gsd, opts.fps, detector=det, ground=ground)


def _walls(opts: RigOptions, fov_w: float, fov_h: float) -> Box:
	"""Arena box less the margin; the session takes off the ball's radius once it knows the model."""
	box = opts.arena_mm or (0.0, 0.0, fov_w, fov_h)
	return inset(box, opts.wall_margin_mm)


def build_dry_rig(opts: RigOptions) -> Rig:
	from prey_eval.scene import SpheroSceneGrabber
	from simulation.zaber_sim import SimulatedGantry
	from sphero.sim import SimulatedSphero

	cfg = load_sim_config()
	fov = _dry_fov(opts)
	w, h = fov.width_mm, fov.height_mm
	clock = VirtualClock()
	zb = cfg.zaber
	# Why travel = FOV: the dry run's rail mm are arena mm (identity map), as characterize --sim.
	gantry = SimulatedGantry(w / 2, h / 2, zb.max_speed_mm_s, zb.max_accel_mm_s2, zb.command_rtt_ms,
		w, h, motion_onset_ms=zb.motion_onset_ms)
	caps = caps_for(opts.sphero_model)
	ball = SimulatedSphero(caps, w * 0.2, h * 0.5, seed=opts.seed, ble_latency_s=opts.ble_latency_s,
		floor_mm=(0.0, 0.0, w, h))
	clock.sims.append(ball)
	clock.gantry = gantry
	cam = FrameTap(SpheroSceneGrabber(fov, opts.fps, clock.now, ball, clock.toy_at, sphero_level=opts.sphero_level,
		capture_s=(cfg.latency.capture_ms if cfg.latency else 7.8) * 1e-3, seed=opts.seed))
	policy = _policy(cfg, opts.seed)
	exp = Experiment(gantry, cam, cfg=cfg.chase, width_mm=w, height_mm=h,
		period_ms=cfg.control_period_ms, stale_ms=cfg.stale_frame_ms,
		pipeline=_pipeline(opts, cfg, fov.gsd_mm_per_px),
		policy=policy)
	meta = {"camera": "dry-run render", "fov_mm": [w, h], "gsd_mm_per_px": fov.gsd_mm_per_px,
		"fps": opts.fps, "sphero_true_aim_deg": ball.aim_deg, "lone_blob_is_toy": opts.lone_blob_is_toy,
		"stack_exclude_mm": opts.stack_exclude_mm or cfg.ferret_exclude_mm}
	return Rig(exp, ball, policy, cfg, _walls(opts, w, h), True, clock, meta, ball, cam)


def _dry_fov(opts: RigOptions) -> CameraFov:
	# Why the rig camera's ground footprint: same arena size as the live run, coarser pixels
	# so the pure-Python blob finder keeps up.
	g = ground_cam_for_serial(opts.serial)
	w_mm, h_mm = (g.width_mm, g.height_mm) if g else (1141.0, 937.0)
	gsd = w_mm / opts.render_width_px
	return CameraFov(opts.render_width_px, int(round(h_mm / gsd)), gsd_mm_per_px=gsd, model="dry-run")


def build_live_rig(opts: RigOptions) -> Rig:
	# Why: a chase test on a silent fallback (stub camera, simulated gantry) would score fiction.
	for k in ("PREY_ACE", "PREY_ACE_REQUIRE", "PREY_ZABER", "PREY_ZABER_REQUIRE"):
		os.environ.setdefault(k, "1")
	os.environ.setdefault("PYLON_SERIAL", opts.serial)
	from basler.factory import open_grabber
	from basler.load import load_camera_config
	from sphero.real import Spherov2Driver
	from zaber.factory import open_gantry

	cfg = load_sim_config()
	settings = dataclasses.replace(load_camera_config(), exposure_time_us=opts.exposure_us,
		gain_db=opts.gain_db, frame_rate_fps=opts.fps)
	gantry, grabber = open_gantry(cfg), FrameTap(open_grabber(settings))
	ground = ground_cam_for_serial(opts.serial)
	if ground is None:
		raise SystemExit(f"no ground calibration for camera {opts.serial} in config/camera_calibration.toml")
	policy = _policy(cfg, opts.seed)
	exp = Experiment(gantry, grabber, cfg=cfg.chase, width_mm=ground.width_mm, height_mm=ground.height_mm,
		period_ms=cfg.control_period_ms, stale_ms=cfg.stale_frame_ms,
		pipeline=_pipeline(opts, cfg, ground.gsd_mm_per_px, ground),
		policy=policy)
	ball = Spherov2Driver(opts.sphero_name)
	meta = {"camera": opts.serial, "fov_mm": [ground.width_mm, ground.height_mm],
		"gsd_mm_per_px": ground.gsd_mm_per_px, "fps": opts.fps, "exposure_us": opts.exposure_us,
		"lone_blob_is_toy": opts.lone_blob_is_toy,
		"stack_exclude_mm": opts.stack_exclude_mm or cfg.ferret_exclude_mm}
	return Rig(exp, ball, policy, cfg, _walls(opts, ground.width_mm, ground.height_mm), False, WallClock(), meta,
		tap=grabber)
