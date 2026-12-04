"""Camera-based soft walls for the Sphero. Box = (x0, y0, x1, y1) arena mm the ball's centre
must stay inside; course in degrees, atan2(vy, vx) with y down."""

from __future__ import annotations

import math

Box = tuple[float, float, float, float]


def ray_to_box(x: float, y: float, course_deg: float, box: Box) -> float:
	"""Distance along the course to the box edge (0 if already outside that way)."""
	a = math.radians(course_deg)
	ux, uy = math.cos(a), math.sin(a)
	lim = []
	for p, u, lo, hi in ((x, ux, box[0], box[2]), (y, uy, box[1], box[3])):
		if u > 1e-9:
			lim.append((hi - p) / u)
		elif u < -1e-9:
			lim.append((lo - p) / u)
	return max(0.0, min(lim)) if lim else 1e9


def deflect(x: float, y: float, course_deg: float, box: Box, margin_mm: float) -> float:
	"""Inside the margin, drop the outward part of the course (slide along the wall);
	if nothing is left, head for the centre. Why: a ferret in a corner turns, it does not
	stop and wait, and a stopped ball would end the mode early."""
	a = math.radians(course_deg)
	ux, uy = math.cos(a), math.sin(a)
	if x - box[0] < margin_mm and ux < 0 or box[2] - x < margin_mm and ux > 0:
		ux = 0.0
	if y - box[1] < margin_mm and uy < 0 or box[3] - y < margin_mm and uy > 0:
		uy = 0.0
	if math.hypot(ux, uy) < 0.3:
		cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
		return math.degrees(math.atan2(cy - y, cx - x))
	return math.degrees(math.atan2(uy, ux))


def inside(x: float, y: float, box: Box) -> bool:
	return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def inset(box: Box, mm: float) -> Box:
	return box[0] + mm, box[1] + mm, box[2] - mm, box[3] - mm
