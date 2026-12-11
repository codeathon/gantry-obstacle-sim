"""Prey mode: the real ferret chases the Sphero, which the engagement policy drives.

Phases: connect → learn the empty arena (no ferret, gantry toy out, ball lifted or
--no-lift) → aim (and speed) calibration → the ferret goes in → chase for N seconds.

Tracks: ball and ferret both from the test's SceneTracker (one background model of the
empty arena; the ferret is the big blob, the ball the ball-sized one left). Each new
frame with both tracked goes to EngagePolicy (chase.sphero_prey settings); its velocity
becomes a Sphero course and speed (sphero.command). When the ball vanishes next to the
ferret, the ferret has it: the ball holds still and the policy counts a catch. When it
vanishes anywhere else, it is lost: stop, nudge, give up after a while (prey_eval.lost).

The Sphero stops on Ctrl-C, low battery, loss it cannot recover from, and on any error.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

from chase.bounds import ArenaBounds
from chase.engage import EngageConfig, EngagePolicy, ferret_chasing
from chase.sphero_prey import SPHERO_LAG_S, sphero_prey_config
from prey_eval.ball_tracker import SceneTracker
from prey_eval.calib_phase import CalibrationPhase
from prey_eval.contact import ContactTracker
from prey_eval.errors import Abort
from prey_eval.lost import LostHandler
from prey_eval.session import SessionOptions, SessionResult, Tick
from prey_eval.stuck import StuckDetector
from prey_eval.video_out import VideoSaver
from sphero.command import Commander
from sphero.protocol import caps_for
from sphero.wall_learn import WallLearner
from sphero.walls import inset
from vision.tracking_frame import TrackingFrame, TrackingQuality, TrackState, TrialPhase

FAR = (-1e5, -1e5)
HELD_MM = 250.0  # ball lost this close to the ferret = the ferret has it
MAX_BALL_MM_S = 1500.0  # faster than any Sphero rolls (Mini 1 m/s spec)
HIDDEN_HOLD_S = 5.0  # after the ball vanishes, look for it only near where it was this long
VEL_WINDOW_S = 0.1
SYNC_FLASHES = 3
LOST_NEAR_MM = 400.0  # ferret this close to where the ball was last seen: it has the ball
LOST_WITH_FERRET_S = 30.0  # then wait this long before 'not tracked' ends the trial
HELD_NUDGE_MM_S = 350.0  # push away from the ferret while the ball is hidden against it
HELD_ON_S, HELD_BURST_S, HELD_TURN_DEG = 0.4, 0.6, 50.0
TRIM_KEEP_SAMPLES = 400  # ~2 s of straight rolling at 200 fps
NO_LIFT_SPOTS, NO_LIFT_UNITS, NO_LIFT_HOP_S = 7, 70, 0.5


@dataclass
class PreyOptions:
	seconds: float
	base_cfg: EngageConfig  # the ferret's numbers (profile, age band)
	lag_s: float = SPHERO_LAG_S
	overrides: dict = field(default_factory=dict)
	held_abort_s: float = 120.0  # Why long: a ferret may carry the ball off and keep it
	drive: bool = True  # False (--prey-still): the ball is never driven; tracked and scored only
	# False (default since 9 Dec 2026, the rig owner's call): any contact counts as a catch —
	# the ball holds still for the policy's caught_hold_s (0 s by default since 9 Dec 2026:
	# no wait at all), then drives again even with the
	# ferret beside it. True (--contact-pause): motors off while the ferret is in contact,
	# until it steps back (prey_eval.contact).
	contact_pause: bool = False
	# True (default since 9 Dec 2026): ball hidden against the ferret → short pushes away from
	# it instead of motors off. Why: in the earlier trials the ball sat dead after a touch and
	# play stopped (rig owner). False (--held-stop): motors off until the ball is seen again.
	held_nudge: bool = True
	# Ball light during the trial. Why white by default: on the mono camera a blue ball has about
	# half the contrast with the floor (31 vs 59–69 grey levels, rig trial 10 Dec 2026), and
	# ferrets have far more L (558 nm) than S (430 nm) cones (~14:1), so white is the brighter
	# stimulus for them too. 'blue' on request (--ball-color blue).
	ball_rgb: tuple[int, int, int] = (255, 255, 255)
	ball_test: bool = False  # --ball-test: no ferret; the ball drives a planned route (prey_eval.ball_test)
	out_dir: object | None = None  # run folder (the ball test's map image goes here)
	video_path: object | None = None  # --save-video: MP4 of the trial with the tracking drawn on


class PreySession:
	def __init__(self, rig, opts: SessionOptions, prey: PreyOptions) -> None:
		self.rig, self.o, self.p = rig, replace(opts, tracking_check=False), prey
		self.res = SessionResult()
		self.t0 = 0.0
		self._seen_t, self._me, self._ferret, self._learning = -1e9, None, None, False
		self._ferret_on = False
		self._ball_hist: deque = deque()
		self._ferret_hist: deque = deque()
		self.held_since: float | None = None
		self.policy: EngagePolicy | None = None
		self.cal = None
		self.contact: ContactTracker | None = None
		self.video: VideoSaver | None = None
		self._stopped = True  # last drive command was a stop
		self.video_note, self.video_lines, self.video_trail = "", None, None

	def run(self) -> SessionResult:
		try:
			self._connect()
			self._warmup()
			if self.p.drive:
				CalibrationPhase(self).run()
			if self.p.ball_test:
				self._ball_test()
				return self.res
			self._ferret_in()
			if self.p.drive:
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
		r.start()
		r.sphero.connect()
		r.sphero.set_led(*self.p.ball_rgb)  # Why white by default: brightest against the stripes (sphero.check)
		self.caps = getattr(r.sim_sphero, "caps", None) or caps_for(r.sphero.model)
		self.walls = inset(r.walls, self.caps.diameter_mm / 2)
		pipe = r.pipeline
		self.tracker = SceneTracker(pipe.px_to_mm, pipe.mm_to_px, r.meta["gsd_mm_per_px"], self.caps.diameter_mm)
		self.tracker.hold_prior_s = HIDDEN_HOLD_S
		self.t0 = r.now()
		self.event("session", "connected", model=r.sphero.model, name=r.sphero.name,
			battery=r.sphero.battery_pct(), walls=[round(v, 1) for v in self.walls])
		self._battery_ok()

	def _prompt(self, text: str) -> None:
		if self.o.prompt is not None:
			self.o.prompt(text + " and press Enter ")

	def _warmup(self) -> None:
		"""Both trackers learn the empty arena: no ferret, no gantry toy, ball out of view."""
		if self.o.no_lift:
			self._warmup_no_lift()
			return
		if self.rig.sim_sphero is not None:
			self.rig.sim_sphero.present = False
		self._prompt("Arena EMPTY: no ferret, gantry toy taken out. Lift the Sphero out of the camera view,")
		self._learning = True
		self.run_for(self.o.warmup_s, lambda tk: None)
		self._learning = False
		if self.rig.sim_sphero is not None:
			self.rig.sim_sphero.present = True
		self._prompt("Place the Sphero near the middle of the floor,")
		self.event("session", "placed")
		self.run_for(0.3, lambda tk: None)

	def _warmup_no_lift(self) -> None:
		"""As Session._warmup_no_lift: hop the ball to a few spots, median of the frames."""
		r, shots = self.rig, []
		self.run_for(0.5, lambda tk: None)
		for k in range(NO_LIFT_SPOTS):
			r.sphero.roll((k * 360.0 * 3 / NO_LIFT_SPOTS) % 360.0, NO_LIFT_UNITS)
			self.run_for(NO_LIFT_HOP_S, lambda tk: None)
			r.sphero.stop()
			self.run_for(0.5, lambda tk: None)
			if r.tap.last is not None:
				shots.append(r.tap.last)
		if len(shots) < 3:
			raise Abort("no-lift warm-up: too few camera frames to learn the empty arena")
		self.tracker.learn_median(shots)
		self.event("session", "placed", no_lift=True, spots=len(shots))

	def _ferret_in(self) -> None:
		if self.rig.sim_ferret is not None:
			self.rig.sim_ferret.present = True
		self._prompt("Put the ferret in the arena,")
		self._ferret_on = self.tracker.find_ferret = True
		self.event("session", "ferret_in")

	def _tune_policy(self) -> None:
		c = self.caps
		cfg = sphero_prey_config(self.p.base_cfg, c.max_speed_mm_s, c.max_accel_mm_s2, self.p.lag_s, **self.p.overrides)
		self.policy = EngagePolicy(replace(cfg, seed=self.o.seed))
		self.event("session", "policy", safe_gap_mm=round(self.policy.safe_gap, 1), lag_s=cfg.loop_delay_s,
			speed_mm_s=round(c.max_speed_mm_s), accel_mm_s2=round(c.max_accel_mm_s2), capture_mm=cfg.capture_mm,
			overrides={k: str(v) for k, v in self.p.overrides.items()})

	def _chase(self) -> None:
		self.cmd = Commander(self.rig.sphero, self.cal)
		self.lost = LostHandler(self.cmd, self.walls, abort_s=self.o.lost_abort_s)
		self.stuck = StuckDetector(window_s=1.0, min_cmd_mm_s=min(80.0, 0.5 * self.caps.max_speed_mm_s), min_move_mm=15.0)
		self.wall_learn = WallLearner(self.walls)
		self.contact = ContactTracker(self.p.base_cfg.capture_mm)
		self._cmd_mm_s, self._course = 0.0, 0.0
		self._start_video()
		self._sync_flash()
		self.event("session", "trial_start", drive=self.p.drive)
		self._next_batt = self.rig.now() + 5.0
		end = self.rig.now() + self.p.seconds
		while self.rig.now() < end:
			self._chase_tick(self.tick())
		self.event("session", "trial_end")
		self.rig.sphero.set_led(0, 255, 0)  # Why: green = trial over, visible on any video
		self.run_for(0.6, lambda tk: self._record(tk, None, None) if tk.new_frame else None)

	def _ball_test(self) -> None:
		from prey_eval.ball_test import BallTest

		self.cmd = Commander(self.rig.sphero, self.cal)
		self.lost = LostHandler(self.cmd, self.walls, abort_s=self.o.lost_abort_s)
		self._cmd_mm_s, self._course = 0.0, 0.0
		self._start_video()
		self._sync_flash()
		self.event("session", "trial_start", ball_test=True)
		self.test = BallTest(self).run()
		self.event("session", "trial_end")
		self.rig.sphero.set_led(0, 255, 0)

	def _sync_flash(self) -> None:
		"""Three blue flashes (0.3 s on, 0.3 s off) to line other cameras up with t_s; each
		flash's start is in events.csv as sync_flash."""
		# Why: the flash must differ from the ball's own colour (blue ball → white flashes).
		flash = (0, 0, 255) if self.p.ball_rgb != (0, 0, 255) else (255, 255, 255)
		for k in range(SYNC_FLASHES):
			self.rig.sphero.set_led(*flash)
			self.event("session", "sync_flash", n=k + 1)
			self.run_for(0.3, lambda tk: self._record(tk, None, None) if tk.new_frame else None)
			self.rig.sphero.set_led(*self.p.ball_rgb)
			self.run_for(0.3, lambda tk: self._record(tk, None, None) if tk.new_frame else None)

	def _start_video(self) -> None:
		# Why on the first frame: the writer needs the frame size, which only the camera knows.
		self._video_wanted = self.p.video_path is not None

	# ---- one chase step

	def _chase_tick(self, tk: Tick) -> None:
		sent, d = None, None
		held = self._held(tk)
		if tk.new_frame:
			self._contact_step(tk, held)
			if tk.me is not None and self.p.drive:
				self.cmd.observe(tk.t, *_vel(self._ball_hist), self.p.lag_s)
		passive = not self.p.drive or (self.p.contact_pause and self.contact.current is not None)
		if not passive and tk.me is not None and self._ferret_gap(tk.me) > 300.0 and self.stuck.update(tk.t, tk.me, self._cmd_mm_s):
			self._stalled(tk)
		if passive or (held and not self.p.held_nudge):
			sent = self._stop(tk.t)
		elif held:
			sent = self._held_nudge(tk.t)
		elif tk.me is None:
			sent = self._lost(tk)
		elif self.wall_learn.backing_off(tk.t):
			sent = self._drive(tk.t, self.wall_learn.backoff_course(*tk.me), self.wall_learn.backoff_mm_s)
		elif tk.new_frame:
			f, nose = self._ferret, getattr(self, "_nose", None)
			self.policy.head = (nose, (f.x_mm, f.y_mm)) if f is not None and nose is not None else None
			d = self.policy(self._frame(tk.t), None, 0.0, 0.0, ArenaBounds(self.walls[0], self.walls[2], self.walls[1], self.walls[3]))
			v = (d.target_vx_mm_s, d.target_vy_mm_s) if d.enable_motion else (0.0, 0.0)
			course = math.degrees(math.atan2(v[1], v[0])) if math.hypot(*v) > 1.0 else self._course
			sent = self._drive(tk.t, course, math.hypot(*v))
		if tk.new_frame or sent is not None:
			self._record(tk, d, sent)
		if tk.t >= self._next_batt:
			self._next_batt = tk.t + 5.0
			self._battery_ok()

	def _drive(self, t: float, course: float, speed: float):
		self._course, self._cmd_mm_s, self._stopped = course, speed, speed <= 0.0
		return self.cmd.drive(t, course, speed)

	def _stop(self, t: float):
		"""Motors off (once). Why: in contact the ferret plays with the ball; a ball that
		drives away, or spins against the animal, ends the play."""
		self._cmd_mm_s = 0.0
		if self._stopped:
			return None
		self._stopped = True
		return self.cmd.stop(t)

	def _held(self, tk: Tick) -> bool:
		"""Ball unseen right next to the ferret: the ferret has it (or is over it)."""
		t = tk.t
		held = tk.me is None and self._ferret is not None and self._me is not None and self._ferret_gap(self._me) < HELD_MM
		if held and self.held_since is None:
			self.held_since = t
		elif not held and self.held_since is not None:
			self.event("session", "released", held_s=round(t - self.held_since, 2))
			self.held_since = None
		if held and t - self.held_since > self.p.held_abort_s:
			raise Abort(f"ball held or hidden next to the ferret for {self.p.held_abort_s:.0f} s")
		return held

	def _held_nudge(self, t: float):
		"""Ball hidden against the ferret: push away from the ferret in bursts (0.4 s on,
		0.2 s off), turning 50° each burst. Why turn: under or beside the animal, straight
		away may be blocked; why bursts: a ball spinning flat out against the ferret goes nowhere."""
		since = t - self.held_since
		k = int(since / HELD_BURST_S)
		if since - k * HELD_BURST_S > HELD_ON_S:
			return self._stop(t)
		if getattr(self, "_held_burst", None) == (self.held_since, k):
			return None
		self._held_burst = (self.held_since, k)
		f, b = self._ferret, self._me
		away = math.degrees(math.atan2(b[1] - f.y_mm, b[0] - f.x_mm))
		turn = HELD_TURN_DEG * ((k + 1) // 2) * (1 if k % 2 else -1)
		return self._drive(t, away + turn, HELD_NUDGE_MM_S)

	def _lost(self, tk: Tick):
		# Why longer next to the ferret (rig trial 10 Dec 2026, 12:24): the ferret lay over the
		# ball at the bottom wall, at the edge of the camera's view; the ball was with it, not
		# lost, and the 8 s limit ended the trial. With the ferret near where the ball was last
		# seen, wait LOST_WITH_FERRET_S (still nudging) before giving up.
		f = self._ferret
		near = f is not None and self._me is not None and math.hypot(f.x_mm - self._me[0], f.y_mm - self._me[1]) < LOST_NEAR_MM
		self.lost.abort_s = LOST_WITH_FERRET_S if near else self.o.lost_abort_s
		sent, ev = self.lost.lost(tk.t, self._me, FAR, False)
		self._cmd_mm_s, self._stopped = 0.0, True
		if ev:
			self.event("session", ev)
		return sent

	def _contact_step(self, tk: Tick, held: bool) -> None:
		if tk.me is not None:
			was = self.lost.found(tk.t)
			if was is not None:
				self.event("session", "reacquired", after_s=round(was, 3))
		bv = _vel(self._ball_hist) if tk.me is not None else None
		ev = self.contact.update(tk.t, tk.me, bv, tk.ferret, self._cmd_mm_s, held)
		if ev == "contact_start":
			ep = self.contact.current
			# No colour change in contact (was red): on the mono camera a red ball reads at ~138/255
			# against ~254 white, and the tracker lost it — 99.6% of unseen frames on 10 Dec 2026
			# fell in contacts, which then could not end (ball unseen), so the ball stayed red until
			# the 8 s 'not tracked' abort. The video label already marks contacts.
			# Why every contact without the pause: the policy's catch hold is then the only
			# thing that keeps the ball still under the ferret.
			if self.policy is not None and (ep.kind == "catch" or not self.p.contact_pause):
				self.policy.caught(tk.t)
			self.event("session", "contact_start", contact=ep.kind, ball_speed_mm_s=round(ep.ball_speed, 1),
				toward_mm_s=round(ep.toward, 1), mode=self.policy.mode if self.policy else "still")
		elif ev == "contact_end":
			d = self.contact.episodes[-1].as_dict()
			d["contact"] = d.pop("kind")
			self.event("session", "contact_end", **d)

	def _stalled(self, tk: Tick) -> None:
		at = [round(v, 1) for v in tk.me]
		if self.wall_learn.stalled(tk.t, tk.me[0], tk.me[1], self._course):
			self.walls = self.lost.walls = self.wall_learn.box
			self.event("session", "wall_learned", at=at, walls=[round(v, 1) for v in self.walls])
			return
		self.event("session", "tracker_stuck", at=at)
		self.tracker.forget(*tk.me)
		self._seen_t, tk.me = -1e9, None

	# ---- tracking

	def tick(self) -> Tick:
		r = self.rig
		r.advance(self.o.tick_s)
		t = r.now()
		frame = r.tap.retrieve_frame()
		if frame is not None:
			self._cam_frame = frame
			self._track(t, frame)
		self.ball_now = self._me if t - self._seen_t <= self.o.fresh_s else None
		f = self._ferret
		if frame is not None and getattr(self, "_video_wanted", False) and frame.pixels is not None:
			self._video_frame(t, frame)
		return Tick(t, frame is not None, self.ball_now, (f.x_mm, f.y_mm) if f else None, None)

	def _track(self, t: float, frame) -> None:
		if frame.pixels is None:
			return
		if self._learning:
			self.tracker.learn(frame)
			return
		held = self.held_since is not None
		# Why: while the ferret has the ball, wait for it to reappear where it went or next to
		# the ferret, however long that takes; jumping to another blob locks onto a ghost.
		self.tracker.hold_prior_s = 1e9 if held else HIDDEN_HOLD_S
		self.tracker.near_ferret(held)
		hit, fer = self.tracker.update_scene(frame)
		self._nose = self.tracker.nose_mm if fer is not None else None
		if hit is not None:
			self._me, self._seen_t = hit, t
			_push(self._ball_hist, t, hit, MAX_BALL_MM_S)
		self._ferret = None
		if fer is not None:
			_push(self._ferret_hist, t, fer)
			self._ferret = _state(self._ferret_hist, fer)
		self._chase_live(t, fer)

	def _chase_live(self, t: float, fer) -> None:
		"""The live chase decision (chase.engage.ferret_chasing), logged per frame, on the
		video and as chase_start / chase_end events."""
		was = getattr(self, "chasing", False)
		b = self._me if t - self._seen_t <= self.o.fresh_s else None
		self.chasing = bool(fer and b and ferret_chasing(fer[0], fer[1], *_vel(self._ferret_hist), b[0], b[1]))
		if self.chasing and not was:
			self._chase_t0 = t
			self.event("session", "chase_start", gap_mm=round(math.dist(fer, b), 1))
		elif was and not self.chasing:
			self.event("session", "chase_end", dur_s=round(t - self._chase_t0, 2))

	def _video_frame(self, t: float, frame) -> None:
		if self.video is None:
			fps = self.rig.meta.get("camera_fps_reported") or self.rig.meta.get("fps") or 200.0
			self.video = VideoSaver(self.p.video_path, float(fps), frame.width_px, frame.height_px)
			if self.video.error:
				print("WARNING: " + self.video.error)
		mm2px = self.rig.pipeline.mm_to_px
		f, ep = self._ferret, self.contact.current if self.contact else None
		label = f"t {t - self.t0:7.2f} s" + self.video_note
		if getattr(self, "chasing", False):
			label += "  CHASING"
		if ep is not None:
			label += f"  CONTACT ({ep.kind})" + ("  held" if self.held_since is not None else "")
		# Why: label colour = state at a glance; red contact, orange chasing, yellow otherwise.
		color = (0, 0, 255) if ep is not None else (0, 165, 255) if getattr(self, "chasing", False) else (0, 255, 255)
		nose = getattr(self, "_nose", None)
		self.video.put(frame.pixels, frame.width_px, frame.height_px, mm2px(*self.ball_now) if self.ball_now else None,
			mm2px(f.x_mm, f.y_mm) if f else None, label, color,
			self.video_lines, [p for _, p in self.video_trail] if self.video_trail else None,
			nose_px=mm2px(*nose) if nose and f else None)

	def _ball_state(self) -> tuple[float, float, float, float]:
		"""(x, y, vx, vy) of the ball, velocity over the last VEL_WINDOW_S of sightings."""
		return (*self._me, *_vel(self._ball_hist))

	def _frame(self, t: float) -> TrackingFrame:
		x, y, vx, vy = self._ball_state()
		sp = math.hypot(vx, vy)
		prey = TrackState(x, y, sp, math.degrees(math.atan2(-vy, vx)) if sp > 1.0 else 0.0, True)
		f = self._ferret or TrackState()
		return TrackingFrame(host_time_ns=int(t * 1e9), ferret=f, prey=prey,
			quality=TrackingQuality(1.0 if self._ferret else 0.0, 1.0), trial_phase=TrialPhase.running)

	def _ferret_gap(self, pos) -> float:
		f = self._ferret
		return 1e9 if f is None or pos is None else math.hypot(f.x_mm - pos[0], f.y_mm - pos[1])

	# ---- loop plumbing (CalibrationPhase uses these too)

	def run_for(self, seconds: float, fn) -> None:
		end = self.rig.now() + seconds
		while self.rig.now() < end:
			fn(self.tick())

	def run_until(self, fn, timeout_s: float) -> None:
		end = self.rig.now() + timeout_s
		while not fn(self.tick()):
			if self.rig.now() > end:
				raise Abort(f"phase did not finish within {timeout_s:.0f} s")

	def _record(self, tk: Tick, d, sent) -> None:
		f, b = self._ferret, tk.me
		row = {"t_s": round(tk.t - self.t0, 4), "new_frame": int(tk.new_frame), "ball_valid": int(b is not None),
			"ball_x": b[0] if b else "", "ball_y": b[1] if b else "", "ferret_valid": int(f is not None),
			"ferret_x": f.x_mm if f else "", "ferret_y": f.y_mm if f else "",
			"gap_mm": round(self._ferret_gap(b), 1) if b and f else "", "held": int(self.held_since is not None),
			"mode": d.reason if d else "", "cmd_vx": d.target_vx_mm_s if d else "", "cmd_vy": d.target_vy_mm_s if d else "",
			"sent_units": sent.units if sent else "", "sent_course": round(sent.course_deg, 1) if sent else "",
			"contact": int(bool(self.contact and self.contact.current)), "chasing": int(getattr(self, "chasing", False)),
			"approaches": self.policy.approaches if self.policy else "", "wins": self.policy.wins if self.policy else "",
			"unplanned": self.policy.unplanned_catches if self.policy else ""}
		nose = getattr(self, "_nose", None)
		row["nose_x"], row["nose_y"] = (nose if nose and f else ("", ""))
		row["ball_angle_deg"] = round(_ball_angle(nose, (f.x_mm, f.y_mm), b), 1) if nose and f and b else ""
		if b:
			_, _, row["ball_vx"], row["ball_vy"] = self._ball_state()
		if tk.new_frame:
			self._camera_cols(row)
		self._truth(row)
		self.res.rows.append(row)

	def _camera_cols(self, row: dict) -> None:
		"""The camera's own frame number and clock, and when the PC got the frame. Why: a jump
		in cam_block beyond cam_skipped (frames the PC skipped while busy) is a frame lost before
		the PC; grab_s − cam_ts_s (less its
		smallest value) is how late a frame reached the PC, the first part of the loop delay."""
		f = getattr(self, "_cam_frame", None)
		if f is None:
			return
		row["cam_block"] = f.camera_block_id if f.camera_block_id >= 0 else ""
		row["cam_skipped"] = f.camera_skipped if f.camera_skipped >= 0 else ""
		row["cam_ts_s"] = round(f.camera_ts_ns * 1e-9, 6) if f.camera_ts_ns else ""
		row["grab_s"] = round(f.host_time_ns * 1e-9 - self.t0, 6) if f.host_time_ns else ""

	def _truth(self, row: dict) -> None:
		r = self.rig
		if r.sim_sphero is not None:
			row["ball_true_x"], row["ball_true_y"] = r.sim_sphero.x, r.sim_sphero.y
		if r.sim_ferret is not None:
			row["ferret_true_x"], row["ferret_true_y"] = r.sim_ferret.x, r.sim_ferret.y

	def _keep_trim(self, cmd) -> None:
		"""Store the learned heading trim with the Sphero's calibration for the next run.
		Only after enough straight rolling (TRIM_KEEP_SAMPLES frames) to trust it."""
		import dataclasses

		from sphero.calibration import load_calibration, save_calibration

		if cmd.trim_samples < TRIM_KEEP_SAMPLES or self.cal is None:
			return
		stored = load_calibration(self.rig.sphero.name, self.o.cal_path)
		if stored is None:
			return
		save_calibration(dataclasses.replace(stored, heading_trim_deg=round(cmd.trim_deg, 2)), self.o.cal_path)
		self.event("session", "heading_trim_saved", trim_deg=round(cmd.trim_deg, 2))

	def _ball_test_results(self) -> None:
		from prey_eval.ball_test import ARRIVE_MM, ball_test_metrics, save_map

		m = ball_test_metrics(self.res.rows, self.test)
		m["route"] = self.test["route"]
		cmd = getattr(self, "cmd", None)
		m["heading_trim_deg"] = round(cmd.trim_deg, 2) if cmd is not None else None
		m["speed_scale"] = round(cmd.speed_scale, 3) if cmd is not None else None
		m["speed_runs"] = self.test.get("speed_runs")
		m["speed_table"] = [(u, round(v, 1)) for u, v in self.cal.speed_table] if self.cal else None
		self.res.meta["ball_test"] = m
		frame = self.rig.tap.last
		if self.p.out_dir is None or frame is None or frame.pixels is None:
			return
		mm2px = self.rig.pipeline.mm_to_px
		route_px = [(n, mm2px(*p)) for n, p in self.test["route"]]
		laps = [[mm2px(r["ball_x"], r["ball_y"]) for r in self.res.rows if r.get("ball_valid") and r.get("new_frame")
			and str(r.get("phase", "")).startswith(f"lap{k} ")] for k in range(1, 4)]
		path = self.p.out_dir / "ball_test_map.png"
		x, y = self.test["route"][0][1]
		arrive_px = abs(mm2px(x + ARRIVE_MM, y)[0] - mm2px(x, y)[0])
		if save_map(path, frame, route_px, laps, arrive_px):
			self.res.meta["ball_test"]["map"] = str(path)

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
		for step in (r.sphero.stop, r.sphero.close, r.shutdown):
			try:
				step()
			except Exception as exc:  # noqa: BLE001 — every stop step must get its chance
				self.event("session", "stop_error", error=repr(exc))
		self.res.events.sort(key=lambda e: e[0])
		self.res.caps = getattr(self, "caps", None)
		self.res.acks = list(getattr(r.sphero, "acks", []))
		# Why relative to t0: the same time base as t_s in recording.csv.
		self.res.sends = [(round(p - self.t0, 4), round(a - self.t0, 4), round(b - self.t0, 4), h, v)
			for p, a, b, h, v in getattr(r.sphero, "sends", [])]
		if self.video is not None:
			self.res.meta_video = self.video.close()
		p = self.policy
		span = (self.res.rows[-1]["t_s"] - self.res.rows[0]["t_s"]) if len(self.res.rows) > 1 else 0.0
		cmd = getattr(self, "cmd", None)
		if cmd is not None and cmd.trim_samples:
			self.event("session", "heading_trim", trim_deg=round(cmd.trim_deg, 2), samples=cmd.trim_samples)
			self._keep_trim(cmd)
		self.res.meta = {"heading_trim_deg": round(cmd.trim_deg, 2) if cmd is not None else None,
			"contacts": self.contact.summary(span) if self.contact else None, "seconds": self.p.seconds,
			"lag_s": self.p.lag_s, "drive": self.p.drive, "video": getattr(self.res, "meta_video", None)}
		if getattr(self, "test", None):
			self._ball_test_results()
		if p is not None:
			self.res.meta.update(safe_gap_mm=p.safe_gap, capture_mm=p.cfg.capture_mm, wins=p.wins,
				unplanned=p.unplanned_catches, approaches=p.approaches)


def _ball_angle(nose, centre, ball) -> float:
	"""Ball's bearing off the ferret's nose line, degrees: 0 = straight ahead, 180 = behind."""
	hx, hy = nose[0] - centre[0], nose[1] - centre[1]
	bx, by = ball[0] - nose[0], ball[1] - nose[1]
	return abs(math.degrees(math.atan2(hx * by - hy * bx, hx * bx + hy * by)))


def _push(h: deque, t: float, xy, max_mm_s: float | None = None) -> None:
	# Why: a jump faster than the ball can roll is a re-acquisition, not motion; a velocity
	# across it scored a 1.4 m/s 'catch' (dry run).
	if max_mm_s and h and t > h[-1][0] and math.hypot(xy[0] - h[-1][1], xy[1] - h[-1][2]) / (t - h[-1][0]) > max_mm_s:
		h.clear()
	h.append((t, *xy))
	while h and h[0][0] < t - 3 * VEL_WINDOW_S:
		h.popleft()


def _vel(h: deque) -> tuple[float, float]:
	"""Velocity over the last VEL_WINDOW_S of a (t, x, y) history; 0 if too short."""
	if len(h) < 2:
		return 0.0, 0.0
	t1 = h[-1][0]
	old = next((p for p in h if p[0] >= t1 - VEL_WINDOW_S), h[0])
	dt = t1 - old[0]
	if dt < 0.03:
		return 0.0, 0.0
	return (h[-1][1] - old[1]) / dt, (h[-1][2] - old[2]) / dt


def _state(h: deque, xy) -> TrackState:
	vx, vy = _vel(h)
	sp = math.hypot(vx, vy)
	return TrackState(xy[0], xy[1], sp, math.degrees(math.atan2(-vy, vx)) if sp > 1.0 else 0.0, True)
