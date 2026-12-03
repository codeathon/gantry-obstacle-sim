"""Scripted toy stimuli. Why: each one isolates a number the chase policy needs.

Every protocol is a drop-in for compute_chase_decision (ChaseController
policy=...), so it runs behind the same stale-frame stop and velocity path as
the real hunt. Coordinates are rail mm (the chase frame). Stimulus moments are
pushed to `self.events` so the recorder can timestamp them exactly.

	gantry_step   no ferret needed: velocity steps → real toy accel / lag
	static_bait   parked toy → approach speed, lunge distance, reach at contact
	sprint_lure   toy bolts when the ferret is close → ferret accel + top speed
	reversals     shuttling toy with random reverses/jinks → reaction latency, turns
	laps          ellipse at a speed ladder → pursuit lead, interest vs toy speed
	random_walk   smooth random motion → general locomotion statistics
	keepaway      the current policy, as a baseline catch/engagement rate
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from characterize.profile import load_profile

from chase.bounds import ArenaBounds
from chase.decision import ChaseDecision
from chase.policy import compute_chase_decision
from vision.tracking_frame import TrackingFrame, TrialPhase


@dataclass
class ProtocolParams:
	max_speed_mm_s: float = 1000.0
	# Why: keep the carriage off the firmware rails without relying on limits.
	wall_margin_mm: float = 60.0
	servo_gain_s: float = 4.0
	servo_accel_mm_s2: float = 2000.0
	# Why: from the measured ferret — "touching" is its capture radius and a
	# sprint is triggered at its lunge distance, so stimuli meet real behaviour.
	contact_mm: float = field(default_factory=lambda: load_profile(worst_case=True).capture_radius_mm)
	trigger_mm: float = field(default_factory=lambda: load_profile(worst_case=True).lunge_distance_mm)
	extra: dict = field(default_factory=dict)

	def get(self, key: str, default: float) -> float:
		return float(self.extra.get(key, default))


class Protocol:
	name = "base"
	needs_ferret = True

	def __init__(self, params: ProtocolParams | None = None, seed: int = 0) -> None:
		self.p = params or ProtocolParams()
		self.rng = random.Random(seed)
		self.seed = seed
		self.events: list[tuple[int, str, dict]] = []
		self.segment = self.name
		self.state = "init"
		self._t0: float | None = None

	def __call__(self, scene: TrackingFrame, cfg, width_mm: float, height_mm: float,
			box: ArenaBounds | None = None) -> ChaseDecision:
		out = ChaseDecision(decision_time_ns=scene.host_time_ns)
		if scene.trial_phase != TrialPhase.running:
			out.reason = "trial_not_running"
			return out
		if self.needs_ferret and not scene.ferret.valid:
			# Why: scripted moves near an untracked ferret are not interpretable.
			out.reason = "no_ferret"
			return out
		box = box or ArenaBounds(0.0, width_mm, 0.0, height_mm)
		t = scene.host_time_ns * 1e-9
		if self._t0 is None:
			self._t0 = t
		vx, vy = self.step(t - self._t0, scene, box)
		vx, vy = self._limit(scene.prey.x_mm, scene.prey.y_mm, vx, vy, box)
		out.enable_motion = True
		out.target_vx_mm_s, out.target_vy_mm_s = vx, vy
		out.reason = f"{self.name}:{self.state}"
		return out

	def step(self, t: float, scene: TrackingFrame, box: ArenaBounds) -> tuple[float, float]:
		raise NotImplementedError

	def emit(self, scene: TrackingFrame, event: str, **detail) -> None:
		detail.setdefault("toy", [round(scene.prey.x_mm, 1), round(scene.prey.y_mm, 1)])
		if scene.ferret.valid:
			detail.setdefault("ferret", [round(scene.ferret.x_mm, 1), round(scene.ferret.y_mm, 1)])
			detail.setdefault("dist_mm", round(scene.distance_mm, 1))
		self.events.append((scene.host_time_ns, event, detail))

	def drain_events(self) -> list[tuple[int, str, dict]]:
		out, self.events = self.events, []
		return out

	def servo(self, x: float, y: float, tx: float, ty: float, vmax: float | None = None) -> tuple[float, float]:
		# Why: velocity-only path; √(2ad) taper stops on target without move_absolute.
		dx, dy = tx - x, ty - y
		d = math.hypot(dx, dy)
		if d < 2.0:
			return 0.0, 0.0
		cap = min(vmax or self.p.max_speed_mm_s, self.p.max_speed_mm_s)
		v = min(cap, d * self.p.servo_gain_s, math.sqrt(2.0 * self.p.servo_accel_mm_s2 * d) * 0.8)
		return dx / d * v, dy / d * v

	def inner(self, box: ArenaBounds) -> ArenaBounds:
		m = self.p.wall_margin_mm
		return ArenaBounds(box.x_min + m, box.x_max - m, box.y_min + m, box.y_max - m)

	def _limit(self, x: float, y: float, vx: float, vy: float, box: ArenaBounds) -> tuple[float, float]:
		s = math.hypot(vx, vy)
		cap = self.p.max_speed_mm_s
		if s > cap:
			vx, vy = vx * cap / s, vy * cap / s
		# Why: soft walls — drop any component that pushes further past the margin.
		inn = self.inner(box)
		if (x <= inn.x_min and vx < 0) or (x >= inn.x_max and vx > 0):
			vx = 0.0
		if (y <= inn.y_min and vy < 0) or (y >= inn.y_max and vy > 0):
			vy = 0.0
		return vx, vy


def _ferret_speed(scene: TrackingFrame) -> float:
	return scene.ferret.speed_mm_s if scene.ferret.valid else 0.0


class GantryStep(Protocol):
	"""Velocity steps along X then Y. Why: measure what the toy can really do."""

	name = "gantry_step"
	needs_ferret = False

	def __init__(self, params: ProtocolParams | None = None, seed: int = 0) -> None:
		super().__init__(params, seed)
		top = self.p.max_speed_mm_s
		self._plan = [(ax, f * top) for ax in "xy" for f in (0.25, 0.5, 1.0)]
		self._i = -1
		self._t_next = 0.0
		self._sign = 1.0

	def step(self, t, scene, box):
		inn = self.inner(box)
		if self._i < 0:
			self.state = "center"
			vx, vy = self.servo(scene.prey.x_mm, scene.prey.y_mm, box.cx, box.cy, 300.0)
			if vx == vy == 0.0:
				self._next(t, scene)
			return vx, vy
		if self._i >= len(self._plan):
			self.state = "done"
			return 0.0, 0.0
		axis, speed = self._plan[self._i]
		pos, lo, hi = (scene.prey.x_mm, inn.x_min, inn.x_max) if axis == "x" else (scene.prey.y_mm, inn.y_min, inn.y_max)
		# Why: reverse before the stopping distance so every step ends in a decel.
		stop_d = speed * speed / (2.0 * self.p.servo_accel_mm_s2) + 20.0
		if (self._sign > 0 and pos > hi - stop_d) or (self._sign < 0 and pos < lo + stop_d):
			self._sign = -self._sign
			self.emit(scene, "step", axis=axis, v_cmd=self._sign * speed)
		if t > self._t_next:
			self._next(t, scene)
		v = self._sign * speed
		self.state = f"{axis}{speed:.0f}"
		return (v, 0.0) if axis == "x" else (0.0, v)

	def _next(self, t: float, scene) -> None:
		self._i += 1
		self._t_next = t + self.p.get("step_dwell_s", 6.0)
		if self._i < len(self._plan):
			axis, speed = self._plan[self._i]
			self.emit(scene, "step", axis=axis, v_cmd=self._sign * speed)


class StaticBait(Protocol):
	"""Toy parked at random spots. Why: approach, lunge onset and reach at contact."""

	name = "static_bait"

	def __init__(self, params: ProtocolParams | None = None, seed: int = 0) -> None:
		super().__init__(params, seed)
		self._target: tuple[float, float] | None = None
		self._t_move = 0.0
		self._touched = False

	def step(self, t, scene, box):
		if self._target is None or t > self._t_move:
			self._pick(t, scene, box)
		px, py = scene.prey.x_mm, scene.prey.y_mm
		vx, vy = self.servo(px, py, *self._target, vmax=self.p.get("reposition_speed", 250.0))
		self.state = "moving" if (vx or vy) else "parked"
		near = scene.ferret.valid and scene.distance_mm < self.p.contact_mm
		if near and not self._touched and self.state == "parked":
			self._touched = True
			self.emit(scene, "contact_proxy")
			# Why: let the ferret hold the toy briefly, then move the bait on.
			self._t_move = min(self._t_move, t + self.p.get("hold_after_contact_s", 3.0))
		return vx, vy

	def _pick(self, t: float, scene, box) -> None:
		inn = self.inner(box)
		pad = self.p.get("bait_pad_mm", 150.0)
		self._target = (
			self.rng.uniform(inn.x_min + pad, inn.x_max - pad),
			self.rng.uniform(inn.y_min + pad, inn.y_max - pad),
		)
		self._t_move = t + self.p.get("park_s", 25.0)
		self._touched = False
		self.emit(scene, "bait", target=[round(v, 1) for v in self._target])


class SprintLure(Protocol):
	"""Wait until the ferret is close, then bolt. Why: ferret accel/top speed from rest."""

	name = "sprint_lure"

	def __init__(self, params: ProtocolParams | None = None, seed: int = 0) -> None:
		super().__init__(params, seed)
		self.state = "arm"
		self._dir = (1.0, 0.0)
		self._t_state = 0.0
		self._start = (0.0, 0.0)

	def step(self, t, scene, box):
		if self.state == "arm":
			return self._arm(t, scene, box)
		if self.state == "bolt":
			return self._bolt(t, scene, box)
		if t - self._t_state > self.p.get("settle_s", 4.0):
			self.state = "arm"
			self._t_state = t
		return 0.0, 0.0

	def _arm(self, t, scene, box):
		# Why: random hold-off so the ferret cannot learn "close → it runs".
		hold = self.p.get("min_arm_s", 0.5)
		if scene.distance_mm < self.p.trigger_mm and t - self._t_state > hold:
			self._dir = self._escape_dir(scene, box)
			self._start = (scene.prey.x_mm, scene.prey.y_mm)
			self.state = "bolt"
			self._t_state = t
			self._speed = self.rng.choice(self._speeds())
			self.emit(scene, "sprint_start", dir=[round(c, 3) for c in self._dir], v_cmd=self._speed)
		return 0.0, 0.0

	def _bolt(self, t, scene, box):
		run = math.hypot(scene.prey.x_mm - self._start[0], scene.prey.y_mm - self._start[1])
		inn = self.inner(box)
		room = _room_along(scene.prey.x_mm, scene.prey.y_mm, *self._dir, inn)
		stop_d = self._speed ** 2 / (2.0 * self.p.servo_accel_mm_s2)
		if run > self.p.get("bolt_mm", 900.0) or room < stop_d + 30.0:
			self.state = "settle"
			self._t_state = t
			self.emit(scene, "sprint_end", run_mm=round(run, 1))
			return 0.0, 0.0
		return self._dir[0] * self._speed, self._dir[1] * self._speed

	def _speeds(self) -> list[float]:
		top = self.p.max_speed_mm_s
		return [top * f for f in (0.5, 0.75, 1.0)]

	def _escape_dir(self, scene, box) -> tuple[float, float]:
		# Why: away from the ferret, but pick the heading with the most rail left.
		inn = self.inner(box)
		ax = math.atan2(scene.prey.y_mm - scene.ferret.y_mm, scene.prey.x_mm - scene.ferret.x_mm)
		best, best_room = (1.0, 0.0), -1.0
		for k in range(-3, 4):
			a = ax + k * math.radians(25)
			ux, uy = math.cos(a), math.sin(a)
			room = _room_along(scene.prey.x_mm, scene.prey.y_mm, ux, uy, inn) * math.cos(k * math.radians(25)) ** 2
			if room > best_room:
				best, best_room = (ux, uy), room
		return best


class Reversals(Protocol):
	"""Shuttle along the long axis, reverse/jink at random. Why: reaction latency."""

	name = "reversals"

	def __init__(self, params: ProtocolParams | None = None, seed: int = 0) -> None:
		super().__init__(params, seed)
		self._sign = 1.0
		self._t_next = 2.0
		self._jink_until = 0.0
		self._jink = (0.0, 0.0)
		self.state = "shuttle"

	def step(self, t, scene, box):
		inn = self.inner(box)
		long_x = inn.width_mm >= inn.height_mm
		speed = self.p.get("shuttle_speed", 0.5 * self.p.max_speed_mm_s)
		pos, lo, hi = (scene.prey.x_mm, inn.x_min, inn.x_max) if long_x else (scene.prey.y_mm, inn.y_min, inn.y_max)
		stop_d = speed * speed / (2.0 * self.p.servo_accel_mm_s2) + 30.0
		if (self._sign > 0 and pos > hi - stop_d) or (self._sign < 0 and pos < lo + stop_d):
			self._sign = -self._sign
			self.emit(scene, "bounce", sign=self._sign)
		if t < self._jink_until:
			self.state = "jink"
			return self._jink
		self._maybe_maneuver(t, scene, speed, long_x)
		self.state = "shuttle"
		# Why: hold the toy on the centre line so jinks always have room both ways.
		c = (scene.prey.y_mm - box.cy) if long_x else (scene.prey.x_mm - box.cx)
		along, across = self._sign * speed, -2.0 * c
		return (along, across) if long_x else (across, along)

	def _maybe_maneuver(self, t, scene, speed: float, long_x: bool) -> None:
		if t < self._t_next:
			return
		self._t_next = t + self.rng.uniform(self.p.get("min_gap_s", 1.5), self.p.get("max_gap_s", 4.0))
		engaged = scene.distance_mm < self.p.get("engage_mm", 900.0)
		if not engaged:
			return
		if self.rng.random() < 0.5:
			self._sign = -self._sign
			self.emit(scene, "maneuver", kind="reverse", sign=self._sign)
			return
		side = self.rng.choice((-1.0, 1.0))
		self._jink_until = t + self.p.get("jink_s", 0.35)
		self._jink = (0.0, side * speed) if long_x else (side * speed, 0.0)
		self.emit(scene, "maneuver", kind="jink", side=side)


class Laps(Protocol):
	"""Ellipse at a speed ladder. Why: pursuit lead and interest vs toy speed."""

	name = "laps"

	def __init__(self, params: ProtocolParams | None = None, seed: int = 0) -> None:
		super().__init__(params, seed)
		top = self.p.max_speed_mm_s
		self._ladder = [s for s in (200.0, 400.0, 600.0, 800.0, 1000.0, 1400.0) if s <= top] or [top]
		self.rng.shuffle(self._ladder)
		self._stage = -1
		self._t_stage = 0.0
		self._dir = 1.0

	def step(self, t, scene, box):
		if self._stage < 0 or t > self._t_stage:
			self._advance(t, scene)
		speed = self._ladder[self._stage % len(self._ladder)]
		inn = self.inner(box)
		a = 0.5 * inn.width_mm * 0.85
		b = 0.5 * inn.height_mm * 0.85
		# Why: a/b-normalised angle → tangent feed-forward plus radial correction.
		ex, ey = (scene.prey.x_mm - box.cx) / a, (scene.prey.y_mm - box.cy) / b
		th = math.atan2(ey, ex)
		tx, ty = -a * math.sin(th) * self._dir, b * math.cos(th) * self._dir
		n = math.hypot(tx, ty) or 1.0
		r_err = 1.0 - math.hypot(ex, ey)
		rx, ry = math.cos(th) * a, math.sin(th) * b
		k = self.p.get("radial_gain", 3.0)
		self.state = f"v{speed:.0f}"
		self.segment = f"laps_v{speed:.0f}"
		return tx / n * speed + rx * r_err * k, ty / n * speed + ry * r_err * k

	def _advance(self, t, scene) -> None:
		self._stage += 1
		self._t_stage = t + self.p.get("stage_s", 30.0)
		self._dir = self.rng.choice((-1.0, 1.0))
		speed = self._ladder[self._stage % len(self._ladder)]
		self.emit(scene, "speed_stage", v_cmd=speed, dir=self._dir)


class RandomWalk(Protocol):
	"""Ornstein–Uhlenbeck velocity. Why: unbiased locomotion sample."""

	name = "random_walk"

	def __init__(self, params: ProtocolParams | None = None, seed: int = 0) -> None:
		super().__init__(params, seed)
		self._v = [0.0, 0.0]
		self._t_last: float | None = None

	def step(self, t, scene, box):
		dt = 0.02 if self._t_last is None else max(1e-3, min(0.1, t - self._t_last))
		self._t_last = t
		tau = self.p.get("tau_s", 0.8)
		sigma = self.p.get("sigma_mm_s", 0.5 * self.p.max_speed_mm_s)
		for i in range(2):
			self._v[i] += -self._v[i] / tau * dt + sigma * math.sqrt(2.0 * dt / tau) * self.rng.gauss(0, 1)
		# Why: walls bend the walk back inward instead of pinning it on a rail.
		inn = self.inner(box)
		m = self.p.get("soft_wall_mm", 200.0)
		px, py = scene.prey.x_mm, scene.prey.y_mm
		wx = max(0.0, inn.x_min + m - px) - max(0.0, px - (inn.x_max - m))
		wy = max(0.0, inn.y_min + m - py) - max(0.0, py - (inn.y_max - m))
		self.state = "walk"
		return self._v[0] + wx * 4.0, self._v[1] + wy * 4.0


class KeepAway(Protocol):
	"""Current soft keep-away, recorded. Why: baseline to beat."""

	name = "keepaway"

	def __call__(self, scene, cfg, width_mm, height_mm, box=None):
		out = compute_chase_decision(scene, cfg, width_mm, height_mm, box)
		self.state = out.reason
		return out


class Sequence(Protocol):
	"""Run several protocols back to back, each for segment_s. Why: one session, many numbers."""

	name = "sequence"
	needs_ferret = False

	def __init__(self, parts: list[Protocol], segment_s: float) -> None:
		super().__init__(parts[0].p, parts[0].seed)
		self.parts = parts
		self.segment_s = segment_s
		self._i = 0
		self._t_seg: float | None = None

	def __call__(self, scene, cfg, width_mm, height_mm, box=None):
		t = scene.host_time_ns * 1e-9
		if scene.trial_phase == TrialPhase.running:
			if self._t_seg is None:
				self._start(scene, t)
			elif t - self._t_seg > self.segment_s:
				self._i = (self._i + 1) % len(self.parts)
				self._start(scene, t)
		part = self.parts[self._i]
		out = part(scene, cfg, width_mm, height_mm, box)
		self.events.extend(part.drain_events())
		self.segment, self.state = part.segment, part.state
		return out

	def _start(self, scene, t: float) -> None:
		self._t_seg = t
		part = self.parts[self._i]
		part._t0 = None
		self.emit(scene, "segment", protocol=part.name)


PROTOCOLS: dict[str, type[Protocol]] = {
	cls.name: cls
	for cls in (GantryStep, StaticBait, SprintLure, Reversals, Laps, RandomWalk, KeepAway)
}


def build(names: list[str], params: ProtocolParams, seed: int, segment_s: float) -> Protocol:
	parts = [PROTOCOLS[n](params, seed + i) for i, n in enumerate(names)]
	return parts[0] if len(parts) == 1 else Sequence(parts, segment_s)


def _room_along(x: float, y: float, ux: float, uy: float, box: ArenaBounds) -> float:
	ts = []
	if ux > 1e-6:
		ts.append((box.x_max - x) / ux)
	elif ux < -1e-6:
		ts.append((box.x_min - x) / ux)
	if uy > 1e-6:
		ts.append((box.y_max - y) / uy)
	elif uy < -1e-6:
		ts.append((box.y_min - y) / uy)
	return max(0.0, min(ts)) if ts else 0.0
