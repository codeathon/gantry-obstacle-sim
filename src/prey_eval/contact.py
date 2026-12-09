"""Contact episodes between the ferret and the ball: catches, touches and pushes.

Why (rig, 8 Dec 2026): the ferret nosed a still Sphero around the arena for three minutes.
Counting every touch as a catch scored that play as the ball failing dozens of times, and
rolling away after each 3 s hold cut the play short. Here one episode lasts from first
contact until the ferret has stepped back for RELEASE_S, and within it:

	catch    the episode began with the ball rolling (the ferret reached a moving ball)
	touch    it began with the ball still (the ferret came to it)
	push     the ball moved while the ferret was on it and the ball was not driving —
	         object play; counted in bouts, with time and distance

Distances are centroid to centroid: a ferret nosing the ball has its centroid half a body
(~150 mm) away, which is about the profile's capture distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

CONTACT_EXTRA_MM = 50.0  # contact: gap < capture + this (or the ball hidden in the ferret)
RELEASE_EXTRA_MM = 100.0  # stepped back: gap > capture + this …
RELEASE_S = 1.5  # … for this long ends the episode
CATCH_BALL_MM_S = 80.0  # ball at least this fast when contact began = a catch
PUSH_MM_S = 40.0  # ball moving at least this, not driven, in contact = pushed
COAST_S = 0.8  # after the last drive command the ball may still be rolling (0.35 s lag + stop)
PUSH_GAP_S = 0.3  # push bouts closer than this are one bout


@dataclass
class Episode:
	start: float
	ball_speed: float  # ball speed when contact began, mm/s
	toward: float  # of that, toward the ferret (bump if > 100)
	end: float | None = None
	held_s: float = 0.0
	push_s: float = 0.0
	push_mm: float = 0.0
	push_bouts: int = 0

	@property
	def kind(self) -> str:
		return "catch" if self.ball_speed >= CATCH_BALL_MM_S else "touch"

	def as_dict(self) -> dict:
		return {"start": round(self.start, 3), "end": None if self.end is None else round(self.end, 3),
			"kind": self.kind, "ball_speed_mm_s": round(self.ball_speed, 1), "toward_mm_s": round(self.toward, 1),
			"held_s": round(self.held_s, 2), "push_s": round(self.push_s, 2), "push_mm": round(self.push_mm, 1),
			"push_bouts": self.push_bouts}


@dataclass
class ContactTracker:
	capture_mm: float
	episodes: list[Episode] = field(default_factory=list)
	_far_since: float | None = None
	_last_t: float | None = None
	_last_drive_t: float = -1e9
	_last_push_t: float = -1e9

	@property
	def current(self) -> Episode | None:
		e = self.episodes[-1] if self.episodes else None
		return e if e is not None and e.end is None else None

	def update(self, t: float, ball, ball_v, ferret, cmd_mm_s: float, held: bool) -> str | None:
		"""One step. ball/ferret: (x, y) mm or None; ball_v: (vx, vy) mm/s; held: ball hidden
		next to the ferret. Returns 'contact_start', 'contact_end' or None."""
		dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
		self._last_t = t
		if cmd_mm_s > 1.0:
			self._last_drive_t = t
		gap = math.hypot(ball[0] - ferret[0], ball[1] - ferret[1]) if ball and ferret else None
		ep = self.current
		if ep is None:
			if held or (gap is not None and gap < self.capture_mm + CONTACT_EXTRA_MM):
				self._start(t, ball, ball_v, ferret)
				return "contact_start"
			return None
		self._account(ep, t, dt, ball, ball_v, held)
		far = (gap is not None and gap > self.capture_mm + RELEASE_EXTRA_MM) or (ferret is None and ball is not None)
		near = held or (gap is not None and not far)
		if near:
			self._far_since = None
			return None
		if not far:
			# Why: unknown (ball or ferret not seen) neither ends nor restarts the step-back
			# clock. Resetting it here kept episodes open 7–21 s on the rig (9 Dec 2026) while
			# the ball flickered out of tracking 400 mm from the ferret.
			return None
		self._far_since = t if self._far_since is None else self._far_since
		if t - self._far_since >= RELEASE_S:
			ep.end, self._far_since = t, None
			return "contact_end"
		return None

	def _start(self, t: float, ball, ball_v, ferret) -> None:
		vx, vy = ball_v or (0.0, 0.0)
		toward = 0.0
		if ball and ferret:
			dx, dy = ferret[0] - ball[0], ferret[1] - ball[1]
			g = math.hypot(dx, dy) or 1.0
			toward = (vx * dx + vy * dy) / g
		self.episodes.append(Episode(t, math.hypot(vx, vy), toward))
		self._far_since = None

	def _account(self, ep: Episode, t: float, dt: float, ball, ball_v, held: bool) -> None:
		if held:
			ep.held_s += dt
			return
		sp = math.hypot(*ball_v) if ball and ball_v else 0.0
		if sp < PUSH_MM_S or t - self._last_drive_t < COAST_S:
			return
		if t - self._last_push_t > PUSH_GAP_S:
			ep.push_bouts += 1
		self._last_push_t = t
		ep.push_s += dt
		ep.push_mm += sp * dt

	def summary(self, span_s: float) -> dict:
		eps = self.episodes
		mins = span_s / 60.0 if span_s else None
		return {"n": len(eps), "per_min": round(len(eps) / mins, 2) if mins else None,
			"catches": sum(e.kind == "catch" for e in eps), "touches": sum(e.kind == "touch" for e in eps),
			"bumps": sum(e.toward > 100.0 for e in eps),
			"contact_s": round(sum(((e.end or self._last_t or e.start) - e.start) for e in eps), 1),
			"held_s": round(sum(e.held_s for e in eps), 1),
			"push_bouts": sum(e.push_bouts for e in eps), "push_s": round(sum(e.push_s for e in eps), 1),
			"push_mm": round(sum(e.push_mm for e in eps)), "longest_episode_s": round(max(
				(((e.end or self._last_t or e.start) - e.start) for e in eps), default=0.0), 1),
			"list": [e.as_dict() for e in eps]}
