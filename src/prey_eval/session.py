"""Run one Sphero-as-ferret chase: connect, learn the empty arena, calibrate, check that the
chase stack tracks the ball, then run the ferret script against the live chase stack.

The Sphero is stopped on Ctrl-C, on tracking loss it cannot recover from, on low battery,
and whenever anything raises — the finally block always stops the ball and the gantry.
"""

from __future__ import annotations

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
from sphero.walls import inset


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
	abort: str | None = None
	meta: dict = field(default_factory=dict)


class Session:
	def __init__(self, rig, opts: SessionOptions) -> None:
		self.rig, self.o = rig, opts
		self.res = SessionResult()
		self.t0 = 0.0
		self._seen_t, self._me, self._dec_id = -1e9, None, None
		self._learning = False
		self.tracker: BallTracker | None = None
		self.cal: Calibration | None = None

	def run(self) -> SessionResult:
		try:
			self._connect()
			self._warmup()
			CalibrationPhase(self).run()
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
			self.o.prompt("Place the Sphero on the arena floor and press Enter " if on_floor else
				"Lift the Sphero off the floor (out of the camera view) and press Enter ")

	def _warmup(self) -> None:
		"""Both trackers must learn the empty arena: AnimalDetector takes its first frame as
		its background, so a ball in it would leave a same-sized ghost where it stood."""
		self._place(False)
		self._learning = True
		self.run_for(self.o.warmup_s, lambda tk: None)
		self._learning = False
		self._place(True)
		self.event("session", "placed")
		self.run_for(0.3, lambda tk: None)

	def _chase(self) -> None:
		r, o = self.rig, self.o
		self.emu = FerretEmulator(o.script, o.targets, self.caps, self.walls, seed=o.seed, standoff_mm=o.standoff_mm)
		self.cmd = Commander(r.sphero, self.cal)
		self.lost = LostHandler(self.cmd, self.walls, abort_s=o.lost_abort_s)
		self.stuck = StuckDetector()
		self.res.static_caps = self.emu.static_caps()
		r.exp.on_operator_key("s")
		self.event("session", "trial_start")
		self._next_batt = r.now() + 5.0
		self.run_until(self._chase_tick, sum(s.duration_s for s in o.script) + 5.0)
		self.event("session", "trial_end")

	def _chase_tick(self, tk: Tick) -> bool:
		if self.stuck.update(tk.t, tk.me, self.emu.cmd):
			self.event("session", "tracker_stuck", at=[round(v, 1) for v in tk.me])
			self.tracker.forget(*tk.me)
			self._seen_t = -1e9
			tk.me = None
		intent = self.emu.update(tk.t, tk.me, tk.toy)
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

	def _near_toy(self) -> bool:
		row = next((r for r in reversed(self.res.rows) if r.get("ball_valid")), None)
		return bool(row and row.get("gap_arena_mm", 1e9) < self.toy_r + 60.0)

	# ---- loop plumbing (also used by CalibrationPhase)

	def tick(self) -> Tick:
		r = self.rig
		r.advance(self.o.tick_s)
		t = r.now()
		got = r.exp.chase_feed_loop(r.poll_time(t))
		toy = r.exp.prey_arena_xy()
		ferret = None
		if got is not None:
			ferret = (got.ferret.x_mm, got.ferret.y_mm) if got.ferret.valid else None
			self._track(t, r.tap.last, toy)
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
			self.res.rows.append(snapshot(self.rig, tk.t - self.t0, tk.new_frame, intent, sent, ball))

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
