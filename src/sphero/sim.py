"""Simulated Sphero for dry runs and tests: BLE latency, command rate, accel and turn limits.

Why it exists: the chase test, its calibration and its metrics must be exercised end to end
before the real ball is on the rig, and the simulated one must fail the same ways — a late
command, a ball that cannot match a ferret's burst, an aim that is wherever it was pointed
when it connected.
"""

from __future__ import annotations

import math
import random
from collections import deque

from sphero.protocol import SpheroCaps


def _wrap(a: float) -> float:
	return (a + 180.0) % 360.0 - 180.0


class SimulatedSphero:
	"""SpheroDriver stepped by the dry-run clock. Positions are arena (camera) mm, y down."""

	# Why: real drive units below ~15 do not overcome rolling friction.
	DEADBAND_UNITS = 15

	def __init__(self, caps: SpheroCaps, x_mm: float, y_mm: float, *, seed: int = 0,
			ble_latency_s: tuple[float, float] = (0.03, 0.08), aim_deg: float | None = None,
			handedness: int = 1, floor_mm: tuple[float, float, float, float] | None = None) -> None:
		self.caps = caps
		self.model = caps.model
		self.name = "SIM-" + caps.model.split()[-1]
		self.rng = random.Random(seed)
		self.x, self.y, self.speed = x_mm, y_mm, 0.0
		# Why: a real Sphero's heading 0 is wherever it was aimed; calibration must find it.
		self.aim_deg = self.rng.uniform(0, 360) if aim_deg is None else aim_deg
		self.handedness = handedness
		self.course = self.aim_deg
		self.latency = ble_latency_s
		self.floor = floor_mm
		self.t = 0.0
		self._want = (0, 0)
		self._sent: tuple[int, int] | None = None
		self._next_send = 0.0
		self._posted: float | None = None
		self._pending: deque[tuple[float, float, tuple[int, int]]] = deque()
		self._active = (0, 0)
		self.acks: deque[tuple[float, float]] = deque(maxlen=5000)
		self.sends: deque[tuple[float, float, float, int, int]] = deque(maxlen=20000)  # as RealSphero.sends
		self.history: deque[tuple[float, float, float]] = deque(maxlen=4000)
		self.led = (0, 0, 0)
		self.connected = False
		self.battery = 100.0
		# Why: the operator holds the ball off the floor while the camera learns the empty
		# arena; the dry-run camera only draws it once placed.
		self.present = True

	# ---- SpheroDriver

	def connect(self) -> None:
		self.connected = True

	def close(self) -> None:
		self.stop()
		self.connected = False

	def roll(self, heading_deg: float, speed: int) -> None:
		self._want = (int(round(heading_deg)) % 360, max(0, min(255, int(round(speed)))))
		self._posted = self.t

	def stop(self) -> None:
		self.roll(self._want[0], 0)

	def set_led(self, r: int, g: int, b: int) -> None:
		self.led = (r, g, b)

	def battery_pct(self) -> float | None:
		return self.battery

	# ---- physics

	def units_to_mm_s(self, units: float) -> float:
		"""The ball's true speed curve (hidden from the chase test; calibration measures it)."""
		if units < self.DEADBAND_UNITS:
			return 0.0
		frac = (units - self.DEADBAND_UNITS) / (255.0 - self.DEADBAND_UNITS)
		return self.caps.max_speed_mm_s * frac ** 0.9

	def step(self, dt: float, t: float) -> None:
		self.t = t
		self._send(t)
		while self._pending and self._pending[0][0] <= t:
			_, posted, self._active = self._pending.popleft()
			if posted is not None:
				self.acks.append((posted, t))
		self._move(dt)
		self.history.append((t, self.x, self.y))
		self.battery = max(0.0, self.battery - dt / 36.0)  # ~1 h per charge

	def _send(self, t: float) -> None:
		# Why: one BLE packet per cmd_interval, newest wanted command wins (as the worker).
		if t < self._next_send or self._want == self._sent:
			return
		self._sent = self._want
		self._next_send = t + self.caps.cmd_interval_s
		self.sends.append((self._posted if self._posted is not None else t, t, t, *self._want))
		self._pending.append((t + self.rng.uniform(*self.latency), self._posted, self._want))

	def _move(self, dt: float) -> None:
		heading, units = self._active
		want_course = self.aim_deg + self.handedness * heading
		err = _wrap(want_course - self.course)
		turn = self.caps.turn_rate_deg_s * dt
		self.course += max(-turn, min(turn, err))
		# Why: the drive must rotate round before it can push the other way.
		target = self.units_to_mm_s(units) * max(0.0, math.cos(math.radians(err)))
		dv = self.caps.max_accel_mm_s2 * dt
		self.speed += max(-dv, min(dv, target - self.speed))
		a = math.radians(self.course)
		self.x += math.cos(a) * self.speed * dt
		self.y += math.sin(a) * self.speed * dt
		self._bump()

	def _bump(self) -> None:
		if self.floor is None:
			return
		x0, y0, x1, y1 = self.floor
		r = self.caps.diameter_mm / 2
		nx, ny = min(max(self.x, x0 + r), x1 - r), min(max(self.y, y0 + r), y1 - r)
		if (nx, ny) != (self.x, self.y):
			self.x, self.y, self.speed = nx, ny, 0.0

	def true_state(self) -> tuple[float, float, float, float]:
		a = math.radians(self.course)
		return self.x, self.y, math.cos(a) * self.speed, math.sin(a) * self.speed

	def at(self, t: float) -> tuple[float, float]:
		"""Position at an earlier time (what an exposure that started then saw)."""
		for ht, hx, hy in reversed(self.history):
			if ht <= t:
				return hx, hy
		return (self.history[0][1], self.history[0][2]) if self.history else (self.x, self.y)
