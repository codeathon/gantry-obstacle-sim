"""Ferret behaviour emulator for the Sphero, closed-loop on the camera and the toy encoder.

Modes (sphero.script): still, stalk, approach, sprint (close in, then a lunge from the
profile's lunge distance at peak speed and accel), orbit, zigzag, retreat, rest, and bouts
(engaged pursuit with lunges for the profile's bout length, then rest for its rest length).
Ideas follow simulation/adversary.py (pursuit, zigzag weave, lunge + cooldown, kit bouts).

Every ferret number the Sphero cannot reach is capped to the Sphero's limits and logged
(CapLog) so the report says how ferret-like the stimulus really was.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field

from sphero.protocol import SpheroCaps
from sphero.script import ModeTargets, Segment
from sphero.walls import Box, deflect, ray_to_box

APPROACH_MODES = ("stalk", "approach", "zigzag", "follow")
CREEP_MM_S = 120.0  # follow: slowest it moves, so the chase stack keeps seeing it


@dataclass
class Intent:
	mode: str
	phase: str
	course_deg: float
	speed_mm_s: float  # what to command now (capped, ramped, wall/standoff limited)
	want_mm_s: float  # the ferret's number for this mode (profile, uncapped)


@dataclass
class CapLog:
	entries: dict = field(default_factory=dict)  # (mode, quantity) → [count, ferret max, cap]

	def note(self, mode: str, what: str, wanted: float, cap: float) -> float:
		if wanted <= cap + 1e-6:
			return wanted
		e = self.entries.setdefault((mode, what), [0, 0.0, cap])
		e[0] += 1
		e[1] = max(e[1], wanted)
		return cap

	def as_list(self) -> list[dict]:
		return [{"mode": m, "quantity": q, "times": n, "ferret": round(w, 1), "sphero_cap": round(c, 1),
			"fraction": round(c / w, 3) if w else None} for (m, q), (n, w, c) in sorted(self.entries.items())]


class FerretEmulator:
	def __init__(self, script: list[Segment], targets: ModeTargets, caps: SpheroCaps, walls: Box,
			seed: int = 0, standoff_mm: float = 120.0, cooldown_s: float = 0.5,
			max_close_s: float = 1.5, wall_margin_mm: float = 40.0) -> None:
		self.segs, self.tg, self.caps, self.walls = list(script), targets, caps, walls
		self.rng = random.Random(seed)
		self.standoff, self.cooldown, self.max_close = standoff_mm, cooldown_s, max_close_s
		self.wall_margin = wall_margin_mm
		self.events: list[tuple[float, str, dict]] = []
		self.cap_log = CapLog()
		self.limits: Counter = Counter()  # runtime wall / standoff slow-downs
		self.i, self.seg_end, self.last_t = -1, 0.0, None
		self.phase, self.course, self.cmd = "", 0.0, 0.0
		self._until = 0.0  # end of lunge / cooldown / bout / rest
		self._close_since = 0.0
		self._bout, self._bout_until = "", 0.0  # engaged-bout / rest state in "bouts"
		self._toy_prev: tuple[float, float, float] | None = None  # (t, x, y) for follow
		self._toy_v = (0.0, 0.0)

	@property
	def done(self) -> bool:
		return self.i >= len(self.segs)

	def _timers_only(self, t: float) -> None:
		if self.mode == "bouts":
			self._bout_tick(t)
		if self.phase == "cool" and t >= self._until:
			self.phase = ""

	def resting(self) -> bool:
		"""Not meant to move now (losing the track then is expected, not a fault)."""
		return self.mode in ("still", "rest") or self.phase in ("rest", "cool")

	@property
	def mode(self) -> str:
		return self.segs[self.i].mode if 0 <= self.i < len(self.segs) else "done"

	def update(self, t: float, me: tuple[float, float] | None, toy: tuple[float, float]) -> Intent:
		if self.last_t is None:
			self.last_t = t
			self._next_segment(t)
		while not self.done and t >= self.seg_end:
			self._next_segment(t)
		dt, self.last_t = max(0.0, t - self.last_t), t
		if self.done:
			self.cmd = 0.0
			return Intent("done", "", self.course, 0.0, 0.0)
		if me is None:
			# Why: never drive blind; the session decides on re-acquiring or aborting.
			self._timers_only(t)
			self.cmd = 0.0
			return Intent(self.mode, "lost" if not self.resting() else self.phase or self.mode,
				self.course, 0.0, 0.0)
		course, want, accel = self._behave(t, me, toy)
		self.course = course
		speed = self._shape(t, me, toy, want, accel, dt)
		return Intent(self.mode, self.phase, self.course, speed, want)

	# ---- segments and events

	def _next_segment(self, t: float) -> None:
		self.i += 1
		if self.done:
			return
		seg = self.segs[self.i]
		self.seg_end = t + seg.duration_s
		self.phase, self._bout = "", ""
		self._until = t
		self._event(t, "mode_start", mode=seg.mode)
		if seg.mode in APPROACH_MODES:
			self._event(t, "approach_start", mode=seg.mode, want_mm_s=self.tg.speed(seg.mode))

	def _event(self, t: float, kind: str, **detail) -> None:
		if "want_mm_s" in detail:
			detail["cmd_mm_s"] = min(detail["want_mm_s"], self.caps.max_speed_mm_s)
		self.events.append((t, kind, detail))

	# ---- behaviours: (course deg, ferret speed, ferret accel)

	def _behave(self, t: float, me, toy) -> tuple[float, float, float]:
		m, tg = self.mode, self.tg
		bearing = math.degrees(math.atan2(toy[1] - me[1], toy[0] - me[0]))
		if m in ("still", "rest"):
			self.phase = m
			return self.course, 0.0, tg.accel_mm_s2
		if m == "sprint":
			return self._lunge_cycle(t, me, toy, bearing, tg.cruise_mm_s)
		if m == "bouts":
			return self._bouts(t, me, toy, bearing)
		self.phase = m
		if m == "zigzag":
			# Why: adversary.py's weave, ±40° at 1 Hz, on the line to the toy.
			return bearing + 40.0 * math.sin(2 * math.pi * 1.0 * t), tg.cruise_mm_s, tg.accel_mm_s2
		if m == "orbit":
			return self._orbit(me, toy, bearing), tg.cruise_mm_s, tg.accel_mm_s2
		if m == "follow":
			course, speed = self._follow(t, me, toy, bearing)
			return course, speed, tg.accel_mm_s2
		if m == "retreat":
			return bearing + 180.0, tg.cruise_mm_s, tg.accel_mm_s2
		return bearing, tg.speed(m), tg.accel_mm_s2

	def _follow(self, t: float, me, toy, bearing: float) -> tuple[float, float]:
		"""Trail the toy at follow_gap_mm: match its speed away from the ball, plus a
		correction for the gap error. Why: running straight at the toy at cruise speed
		(the first version) out-ran a 300 mm/s teasing toy and ended in a catch each time."""
		tg = self.tg
		prev = self._toy_prev
		if prev is not None and t - prev[0] >= 0.05:
			dt = t - prev[0]
			raw = ((toy[0] - prev[1]) / dt, (toy[1] - prev[2]) / dt)
			# Why smooth: encoder steps and frame jitter make a raw difference noisy.
			self._toy_v = (0.7 * self._toy_v[0] + 0.3 * raw[0], 0.7 * self._toy_v[1] + 0.3 * raw[1])
			self._toy_prev = (t, toy[0], toy[1])
		elif prev is None:
			self._toy_prev = (t, toy[0], toy[1])
		b = math.radians(bearing)
		away = self._toy_v[0] * math.cos(b) + self._toy_v[1] * math.sin(b)
		gap = math.hypot(toy[0] - me[0], toy[1] - me[1])
		top = tg.follow_mm_s or tg.cruise_mm_s
		want = min(top, away + 2.0 * (gap - tg.follow_gap_mm))
		# Why never stop: a ball that stops at the trailing gap fades into the chase stack's
		# background, the toy stops seeing it and holds still, and both wait for ever (dry
		# run: 96% 'tracks_invalid'); creeping in instead ended in contact, where the stack
		# cannot see it either. So when the toy will not lead, circle it at the gap.
		if want < CREEP_MM_S:
			lean = max(-45.0, min(45.0, 90.0 * (gap - tg.follow_gap_mm) / tg.follow_gap_mm))
			return bearing - 90.0 + lean, CREEP_MM_S
		return bearing, want

	def _orbit(self, me, toy, bearing: float) -> float:
		gap = math.hypot(toy[0] - me[0], toy[1] - me[1])
		box = self.walls
		room = 0.3 * min(box[2] - box[0], box[3] - box[1])
		radius = max(1.5 * self.tg.capture_mm, min(1.1 * self.tg.lunge_mm, room))
		# Why: circle the toy, steering in or out by the radius error (max 60° off tangent).
		lean = max(-60.0, min(60.0, 120.0 * (gap - radius) / radius))
		return bearing - 90.0 + lean

	def _lunge_cycle(self, t: float, me, toy, bearing: float, close_mm_s: float):
		tg = self.tg
		gap = math.hypot(toy[0] - me[0], toy[1] - me[1])
		if self.phase == "lunge" and t >= self._until:
			self.phase, self._until = "cool", t + self.cooldown
		if self.phase == "cool" and t >= self._until or self.phase not in ("lunge", "cool", "close"):
			self.phase, self._close_since = "close", t
			self._event(t, "approach_start", mode=self.mode, want_mm_s=close_mm_s)
		if self.phase == "close" and (gap < tg.lunge_mm or t - self._close_since > self.max_close):
			# Why the timeout: a toy that keeps beyond lunge range still gets sprinted at,
			# as a frustrated kit does, so every run exercises the evade path.
			self.phase, self._until = "lunge", t + self._lunge_time(gap)
			self._event(t, "lunge_start", mode=self.mode, from_mm=round(gap, 1), want_mm_s=tg.peak_mm_s)
		if self.phase == "lunge":
			return bearing, tg.peak_mm_s, tg.lunge_accel_mm_s2
		if self.phase == "cool":
			return self.course, 0.0, tg.accel_mm_s2
		return bearing, close_mm_s, tg.accel_mm_s2

	def _lunge_time(self, gap: float) -> float:
		"""Time to cover one lunge at the Sphero's capped speed and accel."""
		dist = max(50.0, min(gap - self.standoff, self.tg.lunge_mm))
		v = min(self.tg.peak_mm_s, self.caps.max_speed_mm_s)
		a = min(self.tg.lunge_accel_mm_s2, self.caps.max_accel_mm_s2)
		ta = v / a
		if 0.5 * a * ta * ta >= dist:
			return math.sqrt(2 * dist / a)
		return ta + (dist - 0.5 * a * ta * ta) / v

	def _bouts(self, t: float, me, toy, bearing: float):
		tg = self.tg
		self._bout_tick(t)
		if self._bout == "rest":
			self.phase = "rest"
			return self.course, 0.0, tg.accel_mm_s2
		return self._lunge_cycle(t, me, toy, bearing, tg.chase_mm_s)

	def _bout_tick(self, t: float) -> None:
		"""Bout / rest switching on time alone. Why separate: it must keep running while the
		ball is not tracked, or a faded resting ball would rest to the end of the segment."""
		tg = self.tg
		if self._bout == "" or t >= self._bout_until:
			if self._bout == "bout":
				self._bout, self._bout_until = "rest", t + max(0.5, self.rng.expovariate(1.0 / tg.rest_s))
				self._event(t, "rest_start")
			else:
				self._bout, self._bout_until = "bout", t + max(0.4, self.rng.expovariate(1.0 / tg.bout_s))
				self.phase = ""  # Why: the lunge cycle restarts with a fresh approach
				self._event(t, "bout_start", want_mm_s=tg.chase_mm_s)
		if self._bout == "rest":
			self.phase = "rest"

	# ---- shaping: caps, walls, standoff, ramp

	def _shape(self, t: float, me, toy, want: float, accel: float, dt: float) -> float:
		key = self.mode + (":" + self.phase if self.phase not in ("", self.mode) else "")
		v = self.cap_log.note(key, "speed_mm_s", want, self.caps.max_speed_mm_s)
		a = self.cap_log.note(key, "accel_mm_s2", accel, self.caps.max_accel_mm_s2)
		brake = 0.7 * self.caps.max_accel_mm_s2
		self.course = deflect(me[0], me[1], self.course, self.walls, self.wall_margin)
		v = self._limit("wall", v, math.sqrt(2 * brake * ray_to_box(me[0], me[1], self.course, self.walls)))
		bearing = math.atan2(toy[1] - me[1], toy[0] - me[0])
		toward = math.cos(math.radians(self.course) - bearing)
		if toward > 0.2:
			room = max(0.0, math.hypot(toy[0] - me[0], toy[1] - me[1]) - self.standoff)
			v = self._limit("standoff", v, math.sqrt(2 * brake * room) / toward)
		# Why ramp at the ferret's accel (capped): the Sphero would jump to its own maximum.
		step = (a if v > self.cmd else self.caps.max_accel_mm_s2) * dt
		self.cmd += max(-step, min(step, v - self.cmd))
		return self.cmd

	def _limit(self, why: str, v: float, lim: float) -> float:
		if lim < v - 1.0:
			self.limits[why] += 1
			return lim
		return v

	def static_caps(self) -> list[dict]:
		"""Ferret numbers per mode vs what this Sphero can do, before any run."""
		tg, c = self.tg, self.caps
		rows = []
		for what, ferret, cap in (("stalk speed", tg.stalk_mm_s, c.max_speed_mm_s),
				("cruise speed (p95)", tg.cruise_mm_s, c.max_speed_mm_s),
				("chase speed (p99)", tg.chase_mm_s, c.max_speed_mm_s),
				("lunge peak speed", tg.peak_mm_s, c.max_speed_mm_s),
				("ordinary accel", tg.accel_mm_s2, c.max_accel_mm_s2),
				("lunge accel", tg.lunge_accel_mm_s2, c.max_accel_mm_s2)):
			rows.append({"quantity": what, "ferret": round(ferret, 1), "sphero": round(min(ferret, cap), 1),
				"capped": ferret > cap, "fraction": round(min(1.0, cap / ferret), 3) if ferret else 1.0})
		return rows
