"""Keep-out zone for the Sphero: a disc it must not drive into (the gantry's magnet).

Why: the gantry carriage carries a permanent magnet under the floor; the Sphero Mini's
motor is pulled onto it and stuck there (rig, 8 Dec 2026). The carriage is parked in one
corner during Sphero sessions (the rig owner: bottom right of the camera image), and
every drive command passes filter(): near the disc the part of the velocity toward its
centre is removed (the ball slides along the edge like along a wall); inside it the ball
drives straight out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Why 150 + 60: keeps the ball's centre ≥ ~0.3 m from the camera corner (the soft walls are
# already ~0.1 m in), and clear of the ball test's route corner C (212 mm from the corner).
DEFAULT_RADIUS_MM = 150.0
EDGE_MM = 60.0  # start removing the inward part this far outside the disc (lag × speed)
EXIT_MM_S = 150.0
CORNERS = ("br", "bl", "tr", "tl")


@dataclass(frozen=True)
class KeepOut:
	x: float
	y: float
	r: float

	def gap(self, p) -> float:
		"""Distance from the disc's edge (negative inside)."""
		return math.hypot(p[0] - self.x, p[1] - self.y) - self.r

	def filter(self, pos, course_deg: float, speed: float) -> tuple[float, float]:
		"""(course, speed) with any motion into the disc taken out."""
		if pos is None or speed <= 0.0:
			return course_deg, speed
		d = math.hypot(pos[0] - self.x, pos[1] - self.y)
		if d >= self.r + EDGE_MM:
			return course_deg, speed
		ux, uy = (pos[0] - self.x) / (d or 1.0), (pos[1] - self.y) / (d or 1.0)
		if d < self.r:
			return math.degrees(math.atan2(uy, ux)), max(speed, EXIT_MM_S)
		vx, vy = speed * math.cos(math.radians(course_deg)), speed * math.sin(math.radians(course_deg))
		inward = -(vx * ux + vy * uy)
		if inward <= 0.0:
			return course_deg, speed
		vx, vy = vx + inward * ux, vy + inward * uy
		return math.degrees(math.atan2(vy, vx)), math.hypot(vx, vy)

	def polyline(self, to_px, n: int = 48) -> list[tuple[float, float]]:
		"""The disc's outline in pixels, for the videos."""
		return [to_px(self.x + self.r * math.cos(2 * math.pi * k / n), self.y + self.r * math.sin(2 * math.pi * k / n))
			for k in range(n + 1)]


def corner_keep_out(walls, corner: str | None, radius_mm: float = DEFAULT_RADIUS_MM) -> KeepOut | None:
	"""Disc centred on a corner of the soft-wall box; corner br/bl/tr/tl of the camera
	image (y down: b = large y), or None/'none' for no zone."""
	if not corner or corner == "none":
		return None
	if corner not in CORNERS:
		raise ValueError(f"keep-out corner must be one of {CORNERS} or none, not {corner!r}")
	x0, y0, x1, y1 = walls
	return KeepOut(x1 if corner[1] == "r" else x0, y1 if corner[0] == "b" else y0, radius_mm)
