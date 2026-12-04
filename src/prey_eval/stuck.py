"""Commanded to roll but seen standing still: the tracker holds the wrong blob.

Why: the test's ball tracker never learns what it is locked onto (so a still ball never
fades), which also means a lock on a wrong blob never fades. Moving commands that do not
move the track expose that; the session then makes the tracker forget the spot.
"""

from __future__ import annotations

import math
from collections import deque


class StuckDetector:
	def __init__(self, window_s: float = 0.6, lag_s: float = 0.2, min_cmd_mm_s: float = 150.0,
			min_move_mm: float = 20.0) -> None:
		self.window, self.lag, self.min_cmd, self.min_move = window_s, lag_s, min_cmd_mm_s, min_move_mm
		self.hist: deque = deque()
		self.count = 0

	def update(self, t: float, me, cmd_mm_s: float) -> bool:
		"""True once per stuck episode (history is cleared after a hit)."""
		self.hist.append((t, me, cmd_mm_s))
		while self.hist and self.hist[0][0] < t - self.window:
			self.hist.popleft()
		if me is None or self.hist[0][0] > t - self.window + 0.05:
			return False
		cmds = [c for ht, _, c in self.hist if ht <= t - self.lag]
		if not cmds or min(cmds) < self.min_cmd:
			return False
		old = next((p for ht, p, _ in self.hist if p is not None), None)
		if old is None or math.hypot(me[0] - old[0], me[1] - old[1]) >= self.min_move:
			return False
		self.hist.clear()
		self.count += 1
		return True
