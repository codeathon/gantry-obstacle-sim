"""Chase a policy with a modelled ferret, using the rig's measured delays and limits.

Why: the engagement policy must be judged against the animal it was built for — worst-case
kit speed, acceleration, lunge and capture distance from config/ferret_profile.json, the
camera→Zaber delay and toy follow lag from config/loop_latency.json, and the X-MCC
acceleration — before it meets a real ferret.

Ferret model (worst case unless noted):
	pursuit    run at the toy as seen ferret_reaction_s ago
	intercept  run at where that toy is heading
	herd       get between the toy and the travel centre, then drive it to a wall
	zigzag     approach on a weaving line
	kit        pursuit in bouts with rests (profile engagement bout/rest), not relentless
Inside lunge distance, with its cooldown over, it bursts at peak speed for one lunge.
ferret_reaction_s is not measured (profile _not_measured); 0.1 s is the fast end of the
80–200 ms literature range.
"""

from __future__ import annotations

import math
import random
from collections import Counter, deque
from dataclasses import dataclass, field

from chase.bounds import ArenaBounds
from vision.tracking_frame import TrackingFrame, TrackingQuality, TrackState, TrialPhase

# Why: X-MCC travel from the gantry spec (X 70.3–738.3, Y 70.3–808.6 mm).
TRAVEL = ArenaBounds(70.3, 738.3, 70.3, 808.6)
ARENA_PAD_MM = 150.0  # the 1 m arena extends past the toy's travel
# Safety thresholds for Result (what "at speed" means when judging a run).
FAST_CONTACT_MM_S = 150.0
BUMP_MM_S = 100.0
TOWARD_MM_S, NEAR_MM = 150.0, 400.0
PASS_MM_S, PASS_GAP_MM = 300.0, 200.0
TURN_SPEED_MM_S, TURN_DEG_S = 600.0, 180.0


@dataclass
class FerretModel:
	cruise_mm_s: float
	peak_mm_s: float
	accel_mm_s2: float
	lunge_mm: float
	capture_mm: float
	reaction_s: float = 0.1
	lunge_cooldown_s: float = 0.5
	bout_s: float | None = None
	rest_s: float | None = None
	hold_after_catch_s: float = 3.0


@dataclass
class Timing:
	frame_age_s: float  # exposure → decision (capture + detect + decide)
	motion_onset_s: float  # command → carriage moving
	toy_lag_s: float  # carriage → toy on the floor
	control_period_s: float
	gantry_accel_mm_s2: float
	gantry_speed_mm_s: float
	# None: the gantry (moves any direction at once). Set: a rolling ball (Sphero) whose
	# heading turns at this rate and whose drive only pushes along that heading.
	turn_rate_deg_s: float | None = None


@dataclass
class Result:
	seconds: float
	wins: int = 0
	unplanned_catches: int = 0
	lunges: int = 0
	approaches: int = 0
	min_gap_mm: float = 1e9
	modes: Counter = field(default_factory=Counter)
	# Safety (4 Dec 2026 rules) — time in seconds, measured on the carriage:
	contact_speeds: list = field(default_factory=list)  # toy speed at each catch, mm/s
	contact_toward: list = field(default_factory=list)  # toy speed toward the ferret at each catch
	toward_fast_s: float = 0.0  # toy moving at the ferret > TOWARD_MM_S with gap < NEAR_MM
	pass_fast_s: float = 0.0  # toy > PASS_MM_S inside PASS_GAP_MM, not moving away (crossing)
	fast_turn_s: float = 0.0  # toy > TURN_SPEED_MM_S while turning > TURN_DEG_S ("fast circles")
	play_s: float = 0.0  # gap in the play band (150–450 mm)
	max_toy_speed: float = 0.0

	@property
	def fast_contacts(self) -> int:
		"""Catches with the toy moving fast (fleeing included)."""
		return sum(1 for v in self.contact_speeds if v > FAST_CONTACT_MM_S)

	@property
	def bumps(self) -> int:
		"""Catches with the toy moving INTO the ferret at speed — must be 0."""
		return sum(1 for v in self.contact_toward if v > BUMP_MM_S)

	@property
	def catches_per_min(self) -> float:
		return 60.0 * self.unplanned_catches / self.seconds

	def mode_share(self, mode: str) -> float:
		n = sum(self.modes.values())
		return self.modes.get(mode, 0) / n if n else 0.0


def _frame(t: float, f: tuple, p: tuple) -> TrackingFrame:
	def st(x, y, vx, vy):
		sp = math.hypot(vx, vy)
		return TrackState(x, y, sp, math.degrees(math.atan2(-vy, vx)) if sp > 1 else 0.0, True)
	return TrackingFrame(host_time_ns=int(t * 1e9), ferret=st(*f), prey=st(*p),
		quality=TrackingQuality(1.0, 1.0), trial_phase=TrialPhase.running)


def _limit(vx, vy, tx, ty, a_max, dt):
	ex, ey = tx - vx, ty - vy
	e, a = math.hypot(ex, ey), a_max * dt
	if e > a:
		ex, ey = ex * a / e, ey * a / e
	return vx + ex, vy + ey


class ChaseRun:
	"""One simulated chase at 1 ms steps; call run(seconds)."""

	def __init__(self, policy, ferret: FerretModel, timing: Timing, strategy: str,
			box: ArenaBounds = TRAVEL, seed: int = 0, pad_mm: float = ARENA_PAD_MM) -> None:
		self.policy, self.fm, self.tm, self.strategy, self.box = policy, ferret, timing, strategy, box
		self.rng = random.Random(seed)
		pad = pad_mm
		self._course, self._speed = 0.0, 0.0  # rolling-ball state (turn_rate_deg_s set)
		self.fbox = ArenaBounds(box.x_min - pad, box.x_max + pad, box.y_min - pad, box.y_max + pad)
		self.f = [self.fbox.x_min + 60.0, self.fbox.y_min + 60.0, 0.0, 0.0]
		self.c = [box.cx, box.cy, 0.0, 0.0]
		self.cmd, self.queue = (0.0, 0.0), deque()
		self.f_hist, self.c_hist = deque(maxlen=2000), deque(maxlen=2000)
		self.t, self.next_ctrl = 0.0, 0.0
		self.lunge_until, self.cooldown_until, self.rest_until = -1.0, 0.0, 0.0
		self.bout_end = self._bout_len()
		self._latched = False

	def run(self, seconds: float, dt: float = 1e-3) -> Result:
		res = Result(seconds)
		while self.t < seconds:
			self.f_hist.append((self.t, *self.f))
			self.c_hist.append((self.t, *self.c))
			if self.t >= self.next_ctrl:
				self.next_ctrl += self.tm.control_period_s
				self._control(res)
			self._gantry(dt)
			self._ferret(dt, res)
			self._catch(res)
			self._safety(res, dt)
			self.t += dt
		res.approaches = getattr(self.policy, "approaches", 0)
		return res

	def _at(self, hist, age: float):
		ts = self.t - age
		for h in reversed(hist):
			if h[0] <= ts:
				return h[1:]
		return hist[0][1:]

	def _control(self, res: Result) -> None:
		f = self._at(self.f_hist, self.tm.frame_age_s)
		d = self.policy(_frame(self.t, f, tuple(self.c)), None, 0.0, 0.0, self.box)
		res.modes[d.reason] += 1
		v = (d.target_vx_mm_s, d.target_vy_mm_s) if d.enable_motion else (0.0, 0.0)
		self.queue.append((self.t + self.tm.motion_onset_s, v))

	def _gantry(self, dt: float) -> None:
		while self.queue and self.queue[0][0] <= self.t:
			self.cmd = self.queue.popleft()[1]
		tx, ty = self.cmd
		s = math.hypot(tx, ty)
		if s > self.tm.gantry_speed_mm_s:
			tx, ty = tx * self.tm.gantry_speed_mm_s / s, ty * self.tm.gantry_speed_mm_s / s
		c = self.c
		if self.tm.turn_rate_deg_s:
			c[2], c[3] = self._roll(tx, ty, dt)
		else:
			c[2], c[3] = _limit(c[2], c[3], tx, ty, self.tm.gantry_accel_mm_s2, dt)
		for i, lo, hi in ((0, self.box.x_min, self.box.x_max), (1, self.box.y_min, self.box.y_max)):
			c[i] += c[i + 2] * dt
			if c[i] < lo or c[i] > hi:
				c[i], c[i + 2] = min(max(c[i], lo), hi), 0.0
				self._speed = 0.0  # Why: a wall stops a rolling ball dead (sphero.sim._bump)

	def _roll(self, tx: float, ty: float, dt: float) -> tuple[float, float]:
		"""Rolling ball, as sphero.sim: the heading turns at turn_rate_deg_s and the drive
		pushes only along it (cos of the heading error), speed ramped at the accel limit.
		Why: a Sphero must swing round before it can go the other way; a holonomic model
		made it look as nimble as the gantry."""
		want = math.hypot(tx, ty)
		target = 0.0
		if want > 1.0:
			err = (math.atan2(ty, tx) - self._course + math.pi) % (2 * math.pi) - math.pi
			turn = math.radians(self.tm.turn_rate_deg_s) * dt
			self._course += max(-turn, min(turn, err))
			target = want * max(0.0, math.cos(err))
		dv = self.tm.gantry_accel_mm_s2 * dt
		self._speed += max(-dv, min(dv, target - self._speed))
		return math.cos(self._course) * self._speed, math.sin(self._course) * self._speed

	def toy(self) -> tuple[float, float]:
		"""Where the toy on the floor is (trails the carriage by the measured lag)."""
		x, y, _, _ = self._at(self.c_hist, self.tm.toy_lag_s)
		return x, y

	def _bout_len(self) -> float:
		if self.strategy != "kit" or not self.fm.bout_s:
			return 1e9
		return self.t + self.rng.expovariate(1.0 / max(self.fm.bout_s, 0.3)) + 1.0

	def _ferret(self, dt: float, res: Result) -> None:
		fm, f = self.fm, self.f
		if self.strategy == "kit" and self.t > self.bout_end:
			self.rest_until = self.t + self.rng.expovariate(1.0 / (fm.rest_s or 4.5))
			self.bout_end = self.rest_until + self._bout_len() - self.t
		resting = self.t < self.rest_until
		seen = self._at(self.c_hist, fm.reaction_s + self.tm.toy_lag_s)
		tx, ty = self._target(seen)
		dist = math.hypot(seen[0] - f[0], seen[1] - f[1])
		if not resting and self.t >= self.cooldown_until and self.t > self.lunge_until and dist < fm.lunge_mm:
			self.lunge_until = self.t + self._lunge_s()
			self.cooldown_until = self.lunge_until + fm.lunge_cooldown_s
			res.lunges += 1
		lunging = self.t < self.lunge_until
		if lunging:
			tx, ty = seen[0], seen[1]
		speed = 0.0 if resting else (fm.peak_mm_s if lunging else fm.cruise_mm_s)
		dx, dy = tx - f[0], ty - f[1]
		n = math.hypot(dx, dy) or 1.0
		f[2], f[3] = _limit(f[2], f[3], dx / n * speed, dy / n * speed, fm.accel_mm_s2, dt)
		f[0] = min(max(f[0] + f[2] * dt, self.fbox.x_min), self.fbox.x_max)
		f[1] = min(max(f[1] + f[3] * dt, self.fbox.y_min), self.fbox.y_max)

	def _lunge_s(self) -> float:
		# Why: a lunge covers the measured lunge distance from rest, then ends.
		fm = self.fm
		t1 = fm.peak_mm_s / fm.accel_mm_s2
		return t1 + max(0.0, fm.lunge_mm - 0.5 * fm.accel_mm_s2 * t1 * t1) / fm.peak_mm_s

	def _target(self, seen) -> tuple[float, float]:
		x, y, vx, vy = seen
		f, s = self.f, self.strategy
		if s == "intercept":
			lead = min(math.hypot(x - f[0], y - f[1]) / max(self.fm.cruise_mm_s, 1.0), 0.6)
			return x + vx * lead, y + vy * lead
		if s == "herd":
			ux, uy = x - self.box.cx, y - self.box.cy
			n = math.hypot(ux, uy) or 1.0
			bx, by = x - ux / n * 200.0, y - uy / n * 200.0
			return (bx, by) if math.hypot(f[0] - bx, f[1] - by) > 120.0 else (x, y)
		if s == "zigzag":
			a = math.atan2(y - f[1], x - f[0]) + 0.6 * math.sin(self.t * 3.0)
			return f[0] + math.cos(a) * 500.0, f[1] + math.sin(a) * 500.0
		return x, y

	def _safety(self, res: Result, dt: float) -> None:
		c, f = self.c, self.f
		spd = math.hypot(c[2], c[3])
		res.max_toy_speed = max(res.max_toy_speed, spd)
		dx, dy = f[0] - c[0], f[1] - c[1]
		gap = math.hypot(dx, dy) or 1e-6
		toward = (c[2] * dx + c[3] * dy) / gap
		res.toward_fast_s += dt if (gap < NEAR_MM and toward > TOWARD_MM_S) else 0.0
		# Why "not moving away": fleeing with the ferret on its tail is not crossing its path.
		res.pass_fast_s += dt if (gap < PASS_GAP_MM and spd > PASS_MM_S and toward > -0.5 * spd) else 0.0
		res.play_s += dt if 150.0 <= gap < 450.0 else 0.0
		h = math.atan2(c[3], c[2])
		prev = getattr(self, "_prev_h", None)
		self._prev_h = h if spd > 50.0 else None
		if prev is not None and spd > TURN_SPEED_MM_S:
			turn = abs((h - prev + math.pi) % (2 * math.pi) - math.pi) / dt
			res.fast_turn_s += dt if math.degrees(turn) > TURN_DEG_S else 0.0

	def _catch(self, res: Result) -> None:
		tx, ty = self.toy()
		gap = math.hypot(tx - self.f[0], ty - self.f[1])
		res.min_gap_mm = min(res.min_gap_mm, gap)
		if gap > self.fm.capture_mm * 1.5 or self.t > self.rest_until + 1.0:
			self._latched = False
		if gap >= self.fm.capture_mm or self._latched:
			return
		self._latched = True
		res.contact_speeds.append(math.hypot(self.c[2], self.c[3]))
		dx, dy = self.f[0] - tx, self.f[1] - ty
		res.contact_toward.append((self.c[2] * dx + self.c[3] * dy) / max(gap, 1e-6))
		if getattr(self.policy, "mode", "") == "yield":
			res.wins += 1
		else:
			res.unplanned_catches += 1
		# Why: a ferret that got the toy holds and worries it before chasing again; it lets
		# go after the toy's own hold has ended, so the toy can slip away first.
		self.rest_until = self.t + self.fm.hold_after_catch_s
