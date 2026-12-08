"""Simulated ferret for the prey-mode dry run: it chases the simulated Sphero.

Why its own small model and not simulation.adversary.ChaseRun: the dry run must render the
animal into camera pixels so the real AnimalDetector and ball tracker are exercised; this
steps on the dry run's virtual clock and keeps a position history for the renderer. The
behaviour follows adversary.py's 'kit': pursuit of the ball as seen reaction_s ago, one
lunge at peak speed from lunge distance, a hold after each catch, and rests between bouts.
"""

from __future__ import annotations

import math
import random
from collections import deque

from simulation.adversary import FerretModel


class SimulatedFerret:
	def __init__(self, model: FerretModel, ball, x_mm: float, y_mm: float, floor_mm, *, seed: int = 0,
			length_mm: float = 300.0, width_mm: float = 80.0) -> None:
		self.fm, self.ball, self.floor = model, ball, floor_mm
		self.rng = random.Random(seed)
		self.x, self.y, self.vx, self.vy = x_mm, y_mm, 0.0, 0.0
		self.length, self.width = length_mm, width_mm
		self.present = False  # Why: the operator puts it in after the arena is learned
		self.history: deque = deque(maxlen=4000)
		self.catches = 0
		self._lunge_until, self._cool_until, self._rest_until = -1.0, 0.0, 0.0
		self._bout_end = None
		self._held = False
		self._leave_until = -1.0
		self._h = 0.0  # body heading, rad (kept while it stands still)

	def step(self, dt: float, t: float) -> None:
		if self.present:
			self._move(dt, t)
			self._catch(t)
		if math.hypot(self.vx, self.vy) > 5.0:
			self._h = math.atan2(self.vy, self.vx)
		self.history.append((t, self.x, self.y, self._h))

	def _move(self, dt: float, t: float) -> None:
		fm = self.fm
		self._bouts(t)
		bx, by = self.ball.at(t - fm.reaction_s)
		dist = math.hypot(bx - self.x, by - self.y)
		resting = t < self._rest_until
		if not resting and dist < fm.capture_mm and t >= self._leave_until:
			self._leave_until = t + self.rng.uniform(0.6, 1.5)
		if not resting and t < self._leave_until:
			bx, by = 2 * self.x - bx, 2 * self.y - by  # Why: walk off the ball it dropped
			dist = 1e9
		if not resting and t >= self._cool_until and t > self._lunge_until and dist < fm.lunge_mm:
			self._lunge_until = t + fm.lunge_mm / fm.peak_mm_s + fm.peak_mm_s / (2 * fm.accel_mm_s2)
			self._cool_until = self._lunge_until + fm.lunge_cooldown_s
		speed = 0.0 if resting else (fm.peak_mm_s if t < self._lunge_until else fm.cruise_mm_s)
		n = math.hypot(bx - self.x, by - self.y) or 1.0
		ex, ey = (bx - self.x) / n * speed - self.vx, (by - self.y) / n * speed - self.vy
		e, a = math.hypot(ex, ey), fm.accel_mm_s2 * dt
		if e > a:
			ex, ey = ex * a / e, ey * a / e
		self.vx, self.vy = self.vx + ex, self.vy + ey
		x0, y0, x1, y1 = self.floor
		self.x = min(max(self.x + self.vx * dt, x0), x1)
		self.y = min(max(self.y + self.vy * dt, y0), y1)

	def _bouts(self, t: float) -> None:
		fm = self.fm
		if not fm.bout_s:
			return
		if self._bout_end is None:
			self._bout_end = t + self.rng.expovariate(1.0 / fm.bout_s) + 1.0
		if t > self._bout_end:
			self._rest_until = t + self.rng.expovariate(1.0 / (fm.rest_s or 4.5))
			self._bout_end = self._rest_until + self.rng.expovariate(1.0 / fm.bout_s) + 1.0

	def _catch(self, t: float) -> None:
		bx, by = self.ball.x, self.ball.y
		gap = math.hypot(bx - self.x, by - self.y)
		if gap > self.fm.capture_mm * 1.5:
			self._held = False
		if gap >= self.fm.capture_mm or self._held:
			return
		self._held = True
		self.catches += 1
		# Why: it holds and worries the ball before it chases again (adversary.py), then
		# (in _move) drops it and wanders off a little; a model that stayed on the ball sat
		# on it for good and the dry run never saw the ball again.
		self._rest_until = t + self.fm.hold_after_catch_s

	def at(self, t: float) -> tuple[float, float, float]:
		"""(x, y, heading rad) at an earlier time, for the renderer."""
		for ht, x, y, h in reversed(self.history):
			if ht <= t:
				return x, y, h
		return self.x, self.y, self._h
