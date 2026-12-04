"""Camera course + mm/s → Sphero heading + drive units, sent only when they change.

Why skip unchanged commands: each BLE packet costs 75–120 ms of the link (spherov2's
cmd_safe_interval); re-sending the same roll just delays the next real change.
"""

from __future__ import annotations

from dataclasses import dataclass

from sphero.calibration import Calibration


@dataclass
class Sent:
	t: float
	heading: float
	units: int
	course_deg: float
	speed_mm_s: float


class Commander:
	def __init__(self, driver, cal: Calibration, min_turn_deg: float = 3.0, min_units: int = 2) -> None:
		self.driver, self.cal = driver, cal
		self.min_turn, self.min_units = min_turn_deg, min_units
		self.last: Sent | None = None
		self.sent = 0

	def drive(self, t: float, course_deg: float, speed_mm_s: float) -> Sent | None:
		"""Returns the command if one was posted, else None."""
		units = self.cal.units_for(speed_mm_s)
		heading = self.cal.course_to_heading(course_deg)
		if self.last is not None and not self._changed(heading, units):
			return None
		if units == 0 and self.last is not None:
			heading = self.last.heading  # Why: stopping must not spin the ball round
		self.driver.roll(heading, units)
		self.last = Sent(t, heading, units, course_deg, speed_mm_s)
		self.sent += 1
		return self.last

	def stop(self, t: float) -> Sent:
		self.driver.stop()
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
