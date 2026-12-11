"""Run one Sphero-as-ferret chase: connect, learn the empty arena, calibrate, check that the
chase stack tracks the ball, then run the ferret script against the live chase stack.

The Sphero is stopped on Ctrl-C, on tracking loss it cannot recover from, on low battery,
and whenever anything raises — the finally block always stops the ball and the gantry.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path

from prey_eval.ball_tracker import BallTracker
from prey_eval.calib_phase import CalibrationPhase
from prey_eval.errors import Abort
from prey_eval.lost import LostHandler
from prey_eval.record import snapshot
from prey_eval.stuck import StuckDetector
from sphero.calibration import Calibration
from sphero.command import Commander
from sphero.emulator import FerretEmulator
from sphero.protocol import caps_for
from sphero.script import ModeTargets, Segment
from sphero.wall_learn import WallLearner
from sphero.walls import inset


NO_LIFT_SPOTS = 7
NO_LIFT_UNITS = 70  # ~200 mm/s on the Mini (calibrated table): a ~100 mm hop
NO_LIFT_HOP_S = 0.5


@dataclass
class SessionOptions:
	script: list[Segment]
	targets: ModeTargets
	full_calibration: bool = False
	cal_levels: tuple[int, ...] | None = None  # drive levels of a full calibration (default FULL_LEVELS)
	cal_path: Path | None = None
	strict_check: bool = False  # abort when the tracking check fails (default: warn, mark the run)
	warmup_s: float = 1.0
	still_s: float = 0.4  # parked-centroid jitter window (before the ball starts to fade)
	fade_max_s: float = 3.0
	battery_min_pct: float = 15.0
	lost_abort_s: float = 8.0
	fresh_s: float = 0.08  # ball position older than this counts as lost
	standoff_mm: float = 120.0
	stripe_pitch_mm: float = 52.0
	seed: int = 0
	tick_s: float = 0.001
	# Live: asks the operator to lift / place the ball (input); None = dry run or unattended.
	prompt: object | None = None
	# "ferret": the policy plays against the age band's ferret (config); "sphero": against the
	# measured Sphero, so the toy plays at the edge of what the ball can actually catch.
	policy_pursuer: str = "ferret"
	policy_overrides: dict = field(default_factory=dict)  # EngageConfig fields, e.g. tease_band_mm
	# Learn the empty arena without lifting the ball (operator away from the rig): drive it
	# to several spots and take the per-pixel median (see _warmup_no_lift).
	no_lift: bool = False
	# Ask whether the chase stack's ferret detector tracks the ball (Sphero-as-ferret runs).
	tracking_check: bool = True


@dataclass
class Tick:
	t: float
	new_frame: bool
	me: tuple[float, float] | None  # ball, test tracker, arena mm (fresh enough to steer by)
	ferret: tuple[float, float] | None  # the chase stack's ferret on this frame, arena mm
	toy: tuple[float, float]


@dataclass
class SessionResult:
	rows: list[dict] = field(default_factory=list)
	events: list[tuple] = field(default_factory=list)
	calibration: Calibration | None = None
	check: object | None = None
	caps: object | None = None
	static_caps: list = field(default_factory=list)
	cap_log: list = field(default_factory=list)
	limits: dict = field(default_factory=dict)
	acks: list = field(default_factory=list)
	sends: list = field(default_factory=list)  # BLE sends: (posted, start, done, heading, speed), s from t0
	abort: str | None = None
	meta: dict = field(default_factory=dict)


class Session:
	def __init__(self, rig, opts: SessionOptions) -> None:
		self.rig, self.o = rig, opts
		self.res = SessionResult()
		self.t0 = 0.0
		self._seen_t, self._me, self._dec_id = -1e9, None, None
		self._learning = False
		self._ms: tuple = ("", "")
		self.tracker: BallTracker | None = None
		self.cal: Calibration | None = None

	def run(self) -> SessionResult:
		try:
			self._connect()
			self._warmup()
			CalibrationPhase(self).run()
			self._tune_policy()
			self._chase()
		except KeyboardInterrupt:
			self._abort("ctrl-c")
		except Abort as exc:
			self._abort(str(exc))
		finally:
			self._safe_stop()
		return self.res

	# ---- phases

	def _connect(self) -> None:
		r = self.rig
		r.exp.start()
		r.sphero.connect()
		# Why white: the brightest the ball can be against the stripes (see sphero.check).
		r.sphero.set_led(255, 255, 255)
		self.caps = getattr(r.sim_sphero, "caps", None) or caps_for(r.sphero.model)
		self.walls = inset(r.walls, self.caps.diameter_mm / 2)
		pipe = r.exp.pipeline
		self.tracker = BallTracker(pipe.px_to_mm, pipe.mm_to_px, r.meta["gsd_mm_per_px"], self.caps.diameter_mm)
		lat = r.cfg.latency
		# Why: the toy's measured footprint and follow error, plus 30 mm for the encoder→pixel map.
		self.toy_r = ((lat.toy_diameter_mm or 52.0) / 2 + lat.toy_error_mm if lat else 40.0) + 30.0
		self.t0 = r.now()
		self.event("session", "connected", model=r.sphero.model, name=r.sphero.name,
			battery=r.sphero.battery_pct(), walls=[round(v, 1) for v in self.walls])
		self._battery_ok()

	def _place(self, on_floor: bool) -> None:
		r = self.rig
		if r.sim_sphero is not None:
			r.sim_sphero.present = on_floor
		elif self.o.prompt is not None:
			self.o.prompt("Place the Sphero near the middle of the floor, clear of the toy and the walls, and press Enter " if on_floor else
				"Lift the Sphero off the floor (out of the camera view) and press Enter ")

	def _warmup(self) -> None:
		"""Both trackers must learn the empty arena: AnimalDetector takes its first frame as
		its background, so a ball in it would leave a same-sized ghost where it stood."""
		if self.o.no_lift:
			self._warmup_no_lift()
			return
		self._place(False)
		self._learning = True
		frames: list[float] = []
		self.run_for(self.o.warmup_s, lambda tk: frames.append(tk.t) if tk.new_frame else None)
		self._learning = False
		self.tracker.note_toy(self.rig.exp.prey_arena_xy(), self.toy_r)
		self._loop_rate(frames)
		self._place(True)
		self.event("session", "placed")
		self.run_for(0.3, lambda tk: None)

	def _warmup_no_lift(self) -> None:
		"""Why: with nobody at the rig the ball cannot be lifted out of view. Drive it in a
		star of short hops (heading unknown yet, so the pattern is what matters), grab a
		frame at each stop, and take the median; 7 spots ~100 mm apart leave each pixel
		ball-free in most frames. The chase stack's own detector still learns with the ball
		in view and may see a ghost at the start spot for a few seconds."""
		r = self.rig
		frames: list[float] = []
		self.run_for(0.5, lambda tk: frames.append(tk.t) if tk.new_frame else None)
		shots = []
		for k in range(NO_LIFT_SPOTS):
			r.sphero.roll((k * 360.0 * 3 / NO_LIFT_SPOTS) % 360.0, NO_LIFT_UNITS)
			self.run_for(NO_LIFT_HOP_S, lambda tk: None)
			r.sphero.stop()
			self.run_for(0.5, lambda tk: frames.append(tk.t) if tk.new_frame else None)
			if r.tap.last is not None:
				shots.append(r.tap.last)
		if len(shots) < 3:
			raise Abort("no-lift warm-up: too few camera frames to learn the empty arena")
		self.tracker.learn_median(shots)
		self.tracker.note_toy(r.exp.prey_arena_xy(), self.toy_r)
		self._loop_rate(frames)
		self.event("session", "placed", no_lift=True, spots=len(shots))
		self.run_for(0.3, lambda tk: None)

	def _tune_policy(self) -> None:
		"""Why: the default policy keeps the safe gap a P30–51 kit needs (424 mm, a lunge of
		1.6 m/s at 10.5 m/s²). Against a 0.64 m/s Sphero that holds the toy half a metre
		away all run and there is next to no chase; 'sphero' sizes the gap to this ball."""
		pol, o = self.rig.policy, self.o
		cfg = pol.cfg
		if o.policy_pursuer == "sphero":
			c = self.caps
			toy_d = (self.rig.cfg.latency.toy_diameter_mm if self.rig.cfg.latency else None) or 52.0
			# Why the floor: inside the chase stack's ignore disc round the toy the ball is not
			# seen at all, so the toy cannot answer it; play must happen outside that disc.
			exclude = self.rig.meta.get("stack_exclude_mm") or self.rig.cfg.ferret_exclude_mm or 150.0
			contact = max((c.diameter_mm + toy_d) / 2 + 30.0, exclude + 50.0)
			cfg = dataclasses.replace(cfg, ferret_peak_mm_s=c.max_speed_mm_s, ferret_cruise_mm_s=c.max_speed_mm_s,
				ferret_accel_mm_s2=c.max_accel_mm_s2, capture_mm=contact,
				# Why 0.5 s: the ball has no burst; this is how far it gets in one decisive push.
				lunge_mm=0.5 * c.max_speed_mm_s)
		if o.policy_overrides:
			cfg = dataclasses.replace(cfg, **o.policy_overrides)
		if cfg is not pol.cfg:
			pol.retune(cfg)
		self.event("session", "policy", pursuer=o.policy_pursuer, safe_gap_mm=round(pol.safe_gap, 1),
			escape_room_mm=round(pol.escape_room, 1), capture_mm=round(cfg.capture_mm, 1),
			tease_band_mm=cfg.tease_band_mm, lure_beyond_mm=cfg.lure_beyond_mm)

	def _loop_rate(self, frames: list[float]) -> None:
		"""Frames the loop actually handles per second. Why: the 3 Dec 2026 run handled ~6/s
		of the camera's 169, so the ball was steered on positions 160 ms old."""
		fps = (len(frames) - 1) / (frames[-1] - frames[0]) if len(frames) > 2 and frames[-1] > frames[0] else 0.0
		self.res.meta["loop_fps"] = round(fps, 1)
		self.event("session", "loop_rate", fps=round(fps, 1), camera_fps=self.rig.meta.get("fps"))
		if fps < 60.0:
			print(f"WARNING: the loop handles only {fps:.0f} frames/s (camera {self.rig.meta.get('fps')}). "
				"Steering and scoring will lag; see per-frame timing in recording.csv (loop_ms).")

	def _chase(self) -> None:
		r, o = self.rig, self.o
		self.emu = FerretEmulator(o.script, o.targets, self.caps, self.walls, seed=o.seed, standoff_mm=o.standoff_mm)
		self.cmd = Commander(r.sphero, self.cal)
		self.lost = LostHandler(self.cmd, self.walls, abort_s=o.lost_abort_s)
		# Why relative: the 3 Dec 2026 Mini topped out at 90 mm/s, under the old fixed 150, so a
		# lock on a still ghost was never caught. Slow balls also need a longer window.
		self.stuck = StuckDetector(window_s=1.0, min_cmd_mm_s=min(80.0, 0.5 * self.caps.max_speed_mm_s), min_move_mm=15.0)
		self.wall_learn = WallLearner(self.walls)
		self.res.static_caps = self.emu.static_caps()
		r.exp.on_operator_key("s")
		self.event("session", "trial_start")
		self._next_batt = r.now() + 5.0
		self.run_until(self._chase_tick, sum(s.duration_s for s in o.script) + 5.0)
		self.event("session", "trial_end")

	def _chase_tick(self, tk: Tick) -> bool:
		if self.stuck.update(tk.t, tk.me, self.emu.cmd):
			self._stalled(tk)
		intent = self.emu.update(tk.t, tk.me, tk.toy)
		if tk.me is not None and self.wall_learn.backing_off(tk.t):
			intent.course_deg = self.wall_learn.backoff_course(*tk.me)
			intent.speed_mm_s = self.wall_learn.backoff_mm_s
		if intent.phase == "lost":
			sent, ev = self.lost.lost(tk.t, self._me, tk.toy, self._near_toy())
			if ev:
				self.event("session", ev, near_toy=self._near_toy())
		elif tk.me is None:
			# Why: resting and out of view is safe; hold still, no loss timer.
			sent = self.cmd.drive(tk.t, intent.course_deg, 0.0)
		else:
			was = self.lost.found(tk.t)
			if was is not None:
				self.event("session", "reacquired", after_s=round(was, 3))
			sent = self.cmd.drive(tk.t, intent.course_deg, intent.speed_mm_s)
		self._record(tk, intent, sent)
		if tk.t >= self._next_batt:
			self._next_batt = tk.t + 5.0
			self._battery_ok()
		return self.emu.done

	def _stalled(self, tk: Tick) -> None:
		"""Commanded to roll, seen still: a real wall first (see sphero.wall_learn), a
		tracker locked on the wrong blob if it happens again at the same spot."""
		at = [round(v, 1) for v in tk.me]
		if self.tracker.in_park(*tk.me):
			# Why: a still blob on the toy's start spot is that spot's ghost, not a wall.
			self.event("session", "park_ghost_cleared", at=at)
			self.tracker.clear_park()
			self._seen_t = -1e9
			tk.me = None
			return
		if self.wall_learn.stalled(tk.t, tk.me[0], tk.me[1], self.emu.course):
			walls = self.wall_learn.box
			self.walls = self.emu.walls = self.lost.walls = walls
			self.event("session", "wall_learned", at=at, walls=[round(v, 1) for v in walls])
			return
		self.event("session", "tracker_stuck", at=at)
		self.tracker.forget(*tk.me)
		self._seen_t = -1e9
		tk.me = None

	def _near_toy(self) -> bool:
		row = next((r for r in reversed(self.res.rows) if r.get("ball_valid")), None)
		return bool(row and row.get("gap_arena_mm", 1e9) < self.toy_r + 60.0)

	# ---- loop plumbing (also used by CalibrationPhase)

	def tick(self) -> Tick:
		r = self.rig
		r.advance(self.o.tick_s)
		t = r.now()
		c0 = time.perf_counter()
		got = r.exp.chase_feed_loop(r.poll_time(t))
		c1 = time.perf_counter()
		toy = r.exp.prey_arena_xy()
		ferret = None
		if got is not None:
			ferret = (got.ferret.x_mm, got.ferret.y_mm) if got.ferret.valid else None
			self._track(t, r.tap.last, toy)
			# Why: CPU ms per stage, to find what holds the loop below the camera's rate.
			self._ms = (round((c1 - c0) * 1e3, 2), round((time.perf_counter() - c1) * 1e3, 2))
		self.ball_now = self._me if t - self._seen_t <= self.o.fresh_s else None
		return Tick(t, got is not None, self.ball_now, ferret, toy)

	def _track(self, t: float, frame, toy) -> None:
		if frame is None or frame.pixels is None:
			return
		if self._learning:
			self.tracker.learn(frame)
			return
		hit = self.tracker.update(frame, toy, self.toy_r)
		if hit is not None:
			self._me, self._seen_t = hit, t

	def run_for(self, seconds: float, fn) -> None:
		end = self.rig.now() + seconds
		while self.rig.now() < end:
			fn(self.tick())

	def run_until(self, fn, timeout_s: float) -> None:
		end = self.rig.now() + timeout_s
		while not fn(self.tick()):
			if self.rig.now() > end:
				raise Abort(f"phase did not finish within {timeout_s:.0f} s")

	def _record(self, tk: Tick, intent, sent) -> None:
		d = id(self.rig.exp.chase.last_decision)
		if tk.new_frame or sent is not None or d != self._dec_id:
			self._dec_id = d
			ball = tk.me if tk.new_frame else None
			row = snapshot(self.rig, tk.t - self.t0, tk.new_frame, intent, sent, ball)
			row["stack_ms"], row["track_ms"] = self._ms if tk.new_frame else ("", "")
			self.res.rows.append(row)

	def event(self, source: str, kind: str, **detail) -> None:
		self.res.events.append((self.rig.now() - self.t0, source, kind, detail))

	def _battery_ok(self) -> None:
		pct = self.rig.sphero.battery_pct()
		if pct is not None and pct < self.o.battery_min_pct:
			raise Abort(f"Sphero battery {pct:.0f} % < {self.o.battery_min_pct:.0f} %")

	def _abort(self, why: str) -> None:
		self.res.abort = why
		self.event("session", "abort", reason=why)

	def _safe_stop(self) -> None:
		r = self.rig
		for step in (r.sphero.stop, lambda: r.exp.on_operator_key("e"), r.sphero.close, r.exp.shutdown):
			try:
				step()
			except Exception as exc:  # noqa: BLE001 — every stop step must get its chance
				self.event("session", "stop_error", error=repr(exc))
		self._finish()

	def _finish(self) -> None:
		emu = getattr(self, "emu", None)
		if emu is not None:
			self.res.events += [(t - self.t0, "emulator", k, d) for t, k, d in emu.events]
			self.res.cap_log, self.res.limits = emu.cap_log.as_list(), dict(emu.limits)
		self.res.events.sort(key=lambda e: e[0])
		self.res.caps = getattr(self, "caps", None)
		self.res.acks = list(getattr(self.rig.sphero, "acks", []))
		p = self.rig.policy
		self.res.meta = {"safe_gap_mm": p.safe_gap, "escape_room_mm": p.escape_room,
			"loop_delay_s": p.cfg.loop_delay_s, "capture_mm": p.cfg.capture_mm,
			"lunge_mm": p.cfg.lunge_mm,
			"exclude_mm": self.rig.meta.get("stack_exclude_mm", self.rig.cfg.ferret_exclude_mm)}
