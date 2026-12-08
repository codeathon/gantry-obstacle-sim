"""Camera course + mm/s → Sphero heading + drive units, sent only when they change.

Why skip unchanged commands: each BLE packet costs 75–120 ms of the link (spherov2's
cmd_safe_interval); re-sending the same roll just delays the next real change.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from sphero.calibration import Calibration

TRIM_GAIN = 0.005  # per camera frame (~1 s to settle at 169 fps)
TRIM_MAX_DEG = 30.0
TRIM_MIN_MM_S = 80.0  # only learn from a ball clearly rolling
TRIM_STEADY_S = 0.2  # the command must have been in force this long before the lag


@dataclass
class Sent:
	t: float
	heading: float
	units: int
	course_deg: float
	speed_mm_s: float


class Commander:
	"""Also learns a heading trim from the camera (observe): the calibrated aim was 15° off
	on the rig (8 Dec 2026) and the ball ran 5–10° off every commanded course; the trim is
	the measured course minus the course actually sent, averaged while the ball rolls."""

	def __init__(self, driver, cal: Calibration, min_turn_deg: float = 3.0, min_units: int = 2) -> None:
		self.driver, self.cal = driver, cal
		self.min_turn, self.min_units = min_turn_deg, min_units
		self.last: Sent | None = None
		self.sent = 0
		self.trim_deg = 0.0
		self.trim_samples = 0
		self._sends: deque = deque(maxlen=200)  # (t, course actually sent, units)

	def observe(self, t: float, vx: float, vy: float, lag_s: float) -> None:
		"""Camera velocity of the ball at t: update the heading trim."""
		if self.cal is None or math.hypot(vx, vy) < TRIM_MIN_MM_S:
			return
		ts = t - lag_s
		prior = [s for s in self._sends if s[0] <= ts]
		if not prior or prior[-1][2] == 0 or any(ts - TRIM_STEADY_S < s[0] <= ts for s in self._sends):
			return
		err = (math.degrees(math.atan2(vy, vx)) - prior[-1][1] + 180.0) % 360.0 - 180.0
		if abs(err) > 45.0:
			return  # Why: turning, bumped or pushed — not the aim
		self.trim_deg += TRIM_GAIN * (err - self.trim_deg)
		self.trim_deg = max(-TRIM_MAX_DEG, min(TRIM_MAX_DEG, self.trim_deg))
		self.trim_samples += 1

	def drive(self, t: float, course_deg: float, speed_mm_s: float) -> Sent | None:
		"""Returns the command if one was posted, else None."""
		units = self.cal.units_for(speed_mm_s)
		heading = self.cal.course_to_heading(course_deg - self.trim_deg)
		if self.last is not None and not self._changed(heading, units):
			return None
		if units == 0 and self.last is not None:
			heading = self.last.heading  # Why: stopping must not spin the ball round
		self.driver.roll(heading, units)
		self.last = Sent(t, heading, units, course_deg, speed_mm_s)
		self._sends.append((t, course_deg - self.trim_deg, units))
		self.sent += 1
		return self.last

	def stop(self, t: float) -> Sent:
		self.driver.stop()
		self._sends.append((t, 0.0, 0))
		h = self.last.heading if self.last else 0.0
		self.last = Sent(t, h, 0, self.last.course_deg if self.last else 0.0, 0.0)
		self.sent += 1
		return self.last

	def _changed(self, heading: float, units: int) -> bool:
		last = self.last
		if units == 0 or last.units == 0:
			return units != last.units
		turn = abs((heading - last.heading + 180.0) % 360.0 - 180.0)
		return turn >= self.min_turn or abs(units - last.units) >= self.min_units
