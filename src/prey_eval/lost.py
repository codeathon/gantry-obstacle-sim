"""What the Sphero does when the test's own tracker loses it: stop at once; after a moment
roll slowly away from the toy (or toward the centre) to be seen again; give up after a while.

Why roll at all: the commonest cause is the ball sitting inside the disc round the toy that
both trackers ignore, where it stays invisible until it moves out.
"""

from __future__ import annotations

import math

from prey_eval.errors import Abort


class LostHandler:
	def __init__(self, cmd, walls, abort_s: float = 8.0, nudge_after_s: float = 0.5, nudge_s: float = 0.4,
			nudge_mm_s: float = 150.0, max_nudges: int = 8) -> None:
		self.cmd, self.walls = cmd, walls
		self.abort_s, self.after, self.nudge_s, self.speed, self.max = abort_s, nudge_after_s, nudge_s, nudge_mm_s, max_nudges
		self.since: float | None = None
		self.until = -1.0
		self.nudges = 0

	def found(self, t: float) -> float | None:
		"""Back in view; returns how long it was lost (None if it was not)."""
		was = None if self.since is None else t - self.since
		self.since, self.nudges, self.until = None, 0, -1.0
		return was

	def lost(self, t: float, last_pos, toy, near_toy: bool):
		"""(command sent or None, event name or None). Raises Abort past abort_s."""
		if self.since is None:
			self.since = t
			return self.cmd.stop(t), "tracking_lost"
		if t - self.since > self.abort_s:
			raise Abort(f"Sphero not tracked for {self.abort_s:.1f} s")
		if t < self.until:
			return None, None
		if self.until > 0:
			self.until = -1.0
			return self.cmd.stop(t), None
		if self.nudges < self.max and t - self.since > self.after * (self.nudges + 1):
			self.nudges += 1
			self.until = t + self.nudge_s
			# Why turn 70° per try: the last known position may be stale, so "away" may be wrong.
			course = self._course(last_pos, toy, near_toy) + 70.0 * (self.nudges - 1)
			return self.cmd.drive(t, course, self.speed), "nudge"
		return None, None

	def _course(self, pos, toy, near_toy: bool) -> float:
		w = self.walls
		cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
		x, y = pos or (cx, cy)
		if near_toy:
			return math.degrees(math.atan2(y - toy[1], x - toy[0]))
		return math.degrees(math.atan2(cy - y, cx - x))
