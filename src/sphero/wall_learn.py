"""Learn the real arena walls from where the Sphero gets pinned.

Why: the soft-wall box defaults to the camera view, which can reach past the arena's real
walls. The ball then drives into a real wall the code thinks is still floor, keeps pushing,
and the stuck-track check took the still ball for a tracker fault and dropped it. Here the
first stall at a spot is taken as a wall: that box edge moves in to the ball and the ball
backs off toward the centre. A second stall at the same spot is a tracker fault after all.
"""

from __future__ import annotations

import math

from sphero.walls import Box

MIN_SIDE_MM = 250.0  # never shrink the box below this; past it, blame the tracker
# Why: a stall in mid-floor is a tracker fault, not a wall (3 Dec 2026 run 3 learned a
# 'wall' at x = 590 on a 1040 mm box and lost half the arena).
NEAR_EDGE_MM = 150.0


class WallLearner:
	def __init__(self, box: Box, backoff_s: float = 0.6, backoff_mm_s: float = 300.0,
			same_spot_mm: float = 60.0, same_spot_s: float = 2.5) -> None:
		self.box = box
		self.backoff_s, self.backoff_mm_s = backoff_s, backoff_mm_s
		self.same_mm, self.same_s = same_spot_mm, same_spot_s
		self.until = -1.0
		self.last: tuple[float, float, float] | None = None  # (t, x, y) of the last wall stall
		self.learned = 0

	def stalled(self, t: float, x: float, y: float, course_deg: float) -> bool:
		"""A stall at (x, y) while heading course_deg. True: taken as a wall (box moved in,
		back-off started). False: a repeat at the same spot, or no room; treat as tracker fault."""
		if self.last and t - self.last[0] < self.same_s and math.hypot(x - self.last[1], y - self.last[2]) < self.same_mm:
			return False
		box = _pull_edge(self.box, x, y, course_deg)
		if box is None:
			return False
		self.box, self.last, self.until = box, (t, x, y), t + self.backoff_s
		self.learned += 1
		return True

	def backing_off(self, t: float) -> bool:
		return t < self.until

	def backoff_course(self, x: float, y: float) -> float:
		b = self.box
		return math.degrees(math.atan2((b[1] + b[3]) / 2 - y, (b[0] + b[2]) / 2 - x))


def _pull_edge(box: Box, x: float, y: float, course_deg: float) -> Box | None:
	"""Move the box edge the course points at in to the ball's position, if the ball is near that
	edge (both edges for a diagonal into a corner). None if that would leave a side under MIN_SIDE_MM."""
	a = math.radians(course_deg)
	ux, uy = math.cos(a), math.sin(a)
	x0, y0, x1, y1 = box
	near = (ux > 0.38 and x1 - x < NEAR_EDGE_MM) or (ux < -0.38 and x - x0 < NEAR_EDGE_MM) \
		or (uy > 0.38 and y1 - y < NEAR_EDGE_MM) or (uy < -0.38 and y - y0 < NEAR_EDGE_MM)
	if not near:
		return None
	# Why each edge only when the ball is near it (rig trial 10 Dec 2026): a stall at the right
	# wall heading down-right also pulled the bottom edge up to the ball's y (500 mm, mid-arena),
	# halving the arena for the rest of the trial. A corner still moves both edges.
	if ux > 0.38 and x1 - x < NEAR_EDGE_MM:
		x1 = min(x1, x)
	elif ux < -0.38 and x - x0 < NEAR_EDGE_MM:
		x0 = max(x0, x)
	if uy > 0.38 and y1 - y < NEAR_EDGE_MM:
		y1 = min(y1, y)
	elif uy < -0.38 and y - y0 < NEAR_EDGE_MM:
		y0 = max(y0, y)
	new = (x0, y0, x1, y1)
	# Why keep an unchanged box: the ball can overshoot the soft wall and pin there; it
	# still needs to back off.
	if x1 - x0 < MIN_SIDE_MM or y1 - y0 < MIN_SIDE_MM:
		return None
	return new
