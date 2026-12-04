"""Drive the calibration squares on the rig, one loop pass at a time.

Why a stepper and not a blocking routine: the camera, the tracker and (in a dry run) the
simulated world only advance when the main loop turns, so calibration must share it.
"""

from __future__ import annotations

import math

from sphero.calibration import Leg, fit_heading, leg_stats
from sphero.protocol import SpheroCaps

QUICK_UNITS = 60
FULL_LEVELS = (30, 60, 100, 150, 200, 255)


class SquareCalibrator:
	def __init__(self, driver, levels, box: tuple[float, float, float, float], caps: SpheroCaps,
			leg_s: float = 1.2, settle_s: float = 0.8, lost_s: float = 3.0, leg_lost_s: float = 0.3) -> None:
		self.driver, self.box, self.caps = driver, box, caps
		self.leg_s, self.settle_s, self.lost_s, self.leg_lost_s = leg_s, settle_s, lost_s, leg_lost_s
		self.toy: tuple[float, float] | None = None
		self.todo = [(u, [0, 90, 180, 270]) for u in levels]
		self.legs: list[Leg] = []
		self.leg: Leg | None = None
		self.until = 0.0
		self.last_seen = None
		self.pos = None
		self.done = False
		self.error: str | None = None

	def update(self, t: float, pos: tuple[float, float] | None, new_frame: bool, stack=None,
			toy: tuple[float, float] | None = None) -> bool:
		"""pos: the test's ball tracker; stack: the chase stack's ferret track (or None)."""
		if self.done:
			return True
		self.toy = toy or self.toy
		if pos is not None:
			self.pos, self.last_seen = pos, t
		elif self.last_seen is not None and t - self.last_seen > self.lost_s and self.leg is None and t >= self.until:
			return self._fail("Sphero lost by the camera during calibration")
		elif self.leg is not None and t - max(self.last_seen or 0.0, self.leg.t_cmd) > self.leg_lost_s:
			self._end_leg(t)  # Why: never roll blind; usually it is passing the toy
			return self.done
		if self.leg is None:
			if t >= self.until:
				self._start_leg(t)
			return self.done
		if new_frame:
			self.leg.frames += 1
			if pos is not None:
				self.leg.samples.append((t, pos[0], pos[1]))
			if stack is not None:
				self.leg.stack.append((t, stack[0], stack[1]))
		if t >= self.until or self._near_wall():
			self._end_leg(t)
		return self.done

	def _fail(self, why: str) -> bool:
		self.driver.stop()
		self.error, self.done = why, True
		return True

	def _start_leg(self, t: float) -> None:
		while self.todo and not self.todo[0][1]:
			self.todo.pop(0)
		if not self.todo:
			self.driver.stop()
			self.done = True
			return
		units, headings = self.todo[0]
		h = self._pick(headings)
		headings.remove(h)
		self.leg = Leg(h, units, t)
		self.driver.roll(h, units)
		self.until = t + self.leg_s

	def _end_leg(self, t: float) -> None:
		self.driver.stop()
		self.legs.append(self.leg)
		self.leg = None
		self.until = t + self.settle_s

	def _pick(self, headings: list[int]) -> int:
		"""Heading that points most toward the arena centre (and off the toy), once the aim is known.
		Why: legs cut short by a wall measure acceleration, not speed."""
		stats = [(leg.heading, st) for leg in self.legs if (st := leg_stats(leg))]
		if len(stats) < 2 or self.pos is None or len({h for h, _ in stats}) < 2:
			return headings[0]
		zero, hand, _ = fit_heading(stats)
		cx, cy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
		to_c = math.atan2(cy - self.pos[1], cx - self.pos[0])
		away = None
		if self.toy is not None and math.hypot(self.toy[0] - self.pos[0], self.toy[1] - self.pos[1]) < 450.0:
			away = math.atan2(self.pos[1] - self.toy[1], self.pos[0] - self.toy[0])

		def score(h: int) -> float:
			a = math.radians(zero + hand * h)
			# Why: also steer clear of the toy, which both trackers ignore a disc around.
			return math.cos(a - to_c) + (1.5 * math.cos(a - away) if away is not None else 0.0)
		return max(headings, key=score)

	def _near_wall(self) -> bool:
		s = self.leg.samples
		if len(s) < 4:
			return False
		(t0, x0, y0), (t1, x1, y1) = s[-4], s[-1]
		dt = max(t1 - t0, 1e-6)
		vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
		v = math.hypot(vx, vy)
		if v < 20.0:
			return False  # Why: direction unknown until it rolls; one frame later it is
		# Why: brake at 70 % of the nominal accel so a slow-stopping ball still stays in.
		stop = v * v / (2 * 0.7 * self.caps.max_accel_mm_s2) + self.caps.diameter_mm / 2
		ux, uy = vx / v, vy / v
		px, py = x1 + ux * stop, y1 + uy * stop
		b = self.box
		if b[0] <= px <= b[2] and b[1] <= py <= b[3]:
			return False
		# Why: a leg that starts outside the box (the last one ended there) may still head in.
		cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
		return ux * (cx - x1) + uy * (cy - y1) <= 0.0
