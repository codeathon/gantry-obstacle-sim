"""Engagement chase policy: keep the ferret hunting, leave only when a lunge could land,
and let it win now and then.

Why it replaces the soft keep-away: every distance here comes from measurements — the
ferret profile (capture distance, lunge, acceleration, burst speed), the measured loop
delay and toy follow error, and the gantry's acceleration — instead of hand-tuned gains.

Modes (ChaseDecision.reason):
	lure     ferret far or idle → come closer, wiggle across its view
	tease    ferret just outside the safe gap → jinks, pauses and darts at random
	evade    a lunge could reach the toy within the loop delay → leave at full acceleration
	recover  no threat but backed into a wall/corner → slide back to open travel
	yield    planned win (every 5–8 approaches) → move away slowly, let it catch the toy
	caught   toy was caught → hold still briefly, then carry on
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from chase.bounds import ArenaBounds, bounds_from_size
from chase.decision import ChaseDecision
from vision.tracking_frame import TrackingFrame, TrialPhase


@dataclass(frozen=True)
class EngageConfig:
	capture_mm: float  # ferret–toy centroid distance at contact (profile)
	lunge_mm: float  # distance a burst toward the toy starts from (profile)
	ferret_accel_mm_s2: float
	ferret_peak_mm_s: float  # burst speed
	ferret_cruise_mm_s: float  # what it sustains after a lunge (profile max speed)
	loop_delay_s: float  # camera frame → toy visibly moving (measured)
	toy_error_mm: float  # toy on the floor vs encoder (measured)
	gantry_accel_mm_s2: float
	gantry_speed_mm_s: float
	tease_band_mm: float = 150.0  # play happens between safe gap and safe gap + band
	lure_beyond_mm: float = 250.0  # past the band by this much → come closer
	tease_speed_mm_s: float = 300.0
	lure_speed_mm_s: float = 450.0
	yield_speed_mm_s: float = 150.0
	win_every: tuple[int, int] = (5, 8)  # a planned win after this many approaches
	caught_hold_s: float = 1.5
	yield_max_s: float = 4.0  # a planned win the pursuer does not take ends after this
	approach_speed_mm_s: float = 200.0  # closing faster than this counts as an approach
	horizon_s: float = 0.4
	evade_horizon_s: float = 0.8  # long enough to see a corner coming
	# Not measured (profile _not_measured): how stale the toy position a chasing ferret
	# steers by is. 0.1 s is the fast end of the 80–200 ms literature range.
	ferret_reaction_s: float = 0.1
	seed: int | None = None

	@property
	def safe_gap_mm(self) -> float:
		return safe_gap_mm(self)


# --------------------------------------------------------------------------- kinematics

def ferret_reach_mm(t: float, accel: float, peak: float) -> float:
	"""Farthest a ferret starting from rest gets in t seconds (worst case)."""
	t1 = peak / accel
	if t < t1:
		return 0.5 * accel * t * t
	return 0.5 * accel * t1 * t1 + peak * (t - t1)


def pursuer_reach_mm(t: float, c: "EngageConfig") -> float:
	"""Worst-case chaser: one lunge from rest at burst speed, then it keeps running at its
	sustained speed. Why: a model that stops after the lunge makes corners look safe."""
	a, pk = c.ferret_accel_mm_s2, c.ferret_peak_mm_s
	t1 = pk / a
	t_lunge = t1 + max(0.0, c.lunge_mm - 0.5 * a * t1 * t1) / pk
	if t <= t_lunge:
		return min(ferret_reach_mm(t, a, pk), c.lunge_mm)
	return c.lunge_mm + c.ferret_cruise_mm_s * (t - t_lunge)


def toy_escape_mm(t: float, delay: float, accel: float, speed: float) -> float:
	"""How far the toy gets in t seconds when it starts reacting after delay."""
	tt = max(0.0, t - delay)
	ta = speed / accel
	if tt < ta:
		return 0.5 * accel * tt * tt
	return 0.5 * accel * ta * ta + speed * (tt - ta)


def lunge_gain_mm(c: EngageConfig, dt: float = 1e-3) -> float:
	"""How much closer a lunge from rest gets before it runs out (lunge distance), with the
	toy fleeing straight away after the loop delay."""
	gain, t = 0.0, 0.0
	while ferret_reach_mm(t, c.ferret_accel_mm_s2, c.ferret_peak_mm_s) < c.lunge_mm:
		f = ferret_reach_mm(t, c.ferret_accel_mm_s2, c.ferret_peak_mm_s)
		gain = max(gain, f - toy_escape_mm(t, c.loop_delay_s, c.gantry_accel_mm_s2, c.gantry_speed_mm_s))
		t += dt
	return max(gain, c.lunge_mm - toy_escape_mm(t, c.loop_delay_s, c.gantry_accel_mm_s2, c.gantry_speed_mm_s))


def safe_gap_mm(c: EngageConfig) -> float:
	# Why: start a lunge from this far and the toy, leaving after the loop delay, stays
	# outside the capture distance plus where the toy really is vs the encoder.
	return c.capture_mm + lunge_gain_mm(c) + c.toy_error_mm


def escape_room_mm(c: EngageConfig) -> float:
	"""Travel the toy uses while out-running one lunge (needs this much behind it)."""
	t, step = 0.0, 1e-3
	while ferret_reach_mm(t, c.ferret_accel_mm_s2, c.ferret_peak_mm_s) < c.lunge_mm:
		t += step
	return toy_escape_mm(t, c.loop_delay_s, c.gantry_accel_mm_s2, c.gantry_speed_mm_s)


# --------------------------------------------------------------------------- state

@dataclass
class _Scene:
	t: float
	px: float
	py: float
	pvx: float
	pvy: float
	fx: float  # ferret predicted to when the toy will actually move
	fy: float
	fvx: float
	fvy: float
	gap: float  # predicted gap
	gap_now: float  # gap in this frame
	closing: float  # ferret speed toward the toy (mm/s, + = closing)


def _vel(speed: float, direction_deg: float) -> tuple[float, float]:
	# Why: TrackState direction 0 = +x, 90 = up (image y flipped), as fill_tracking_derived.
	a = math.radians(direction_deg)
	return math.cos(a) * speed, -math.sin(a) * speed


def _closest(a: tuple[float, float], b: tuple[float, float]) -> float:
	"""Smallest |a + u (b − a)| for u in [0, 1]."""
	dx, dy = b[0] - a[0], b[1] - a[1]
	n = dx * dx + dy * dy
	u = 0.0 if n < 1e-9 else max(0.0, min(1.0, -(a[0] * dx + a[1] * dy) / n))
	return math.hypot(a[0] + u * dx, a[1] + u * dy)


def _room(x: float, y: float, box: ArenaBounds) -> float:
	return min(x - box.x_min, box.x_max - x, y - box.y_min, box.y_max - y)


# --------------------------------------------------------------------------- policy

class EngagePolicy:
	"""Callable with the ChaseController policy signature. Holds mode, win counter and the
	random play state between frames."""

	def __init__(self, cfg: EngageConfig) -> None:
		self.retune(cfg)
		self.rng = random.Random(cfg.seed)
		self.mode = "lure"
		self.approaches = 0
		self.next_win = self.rng.randint(*cfg.win_every)
		self.wins = 0
		self.unplanned_catches = 0
		self._approaching = False
		self._hold_until = -1.0
		self._play = "orbit"
		self._play_until = -1.0
		self._orbit = 1
		self._gap_jitter = 0.0
		self._last_v = (0.0, 0.0)
		self._last_mode = ""
		self._play_switched = -1.0  # when the play sub-behaviour last changed

	def __call__(self, scene: TrackingFrame, _cfg=None, w: float = 0.0, h: float = 0.0,
			bounds: ArenaBounds | None = None) -> ChaseDecision:
		out = ChaseDecision(decision_time_ns=scene.host_time_ns)
		if scene.trial_phase != TrialPhase.running:
			out.reason = "trial_not_running"
			return out
		if not scene.both_valid() or scene.quality.ferret_confidence < 0.3:
			out.reason = "tracks_invalid"
			return out
		box = bounds or bounds_from_size(w, h)
		s = self._scene(scene)
		self.mode = self._choose_mode(s, box)
		vx, vy = self._command(s, box)
		self._last_v, self._last_mode = (vx, vy), self.mode
		out.enable_motion = True
		out.target_vx_mm_s, out.target_vy_mm_s = vx, vy
		out.reason = self.mode
		out.gap_error_mm = self.safe_gap - s.gap
		out.threat = max(0.0, min(1.0, (self.safe_gap + self.cfg.tease_band_mm - s.gap) / self.cfg.tease_band_mm))
		spd = math.hypot(vx, vy)
		out.flee_direction_deg = math.degrees(math.atan2(-vy, vx)) if spd > 1 else 0.0
		return out

	def _scene(self, f: TrackingFrame) -> _Scene:
		c = self.cfg
		fvx, fvy = _vel(f.ferret.speed_mm_s, f.ferret.direction_deg)
		pvx, pvy = _vel(f.prey.speed_mm_s, f.prey.direction_deg)
		# Why: the toy only moves loop_delay after this frame; act on where the ferret will be.
		fx, fy = f.ferret.x_mm + fvx * c.loop_delay_s, f.ferret.y_mm + fvy * c.loop_delay_s
		px, py = f.prey.x_mm, f.prey.y_mm
		gap_now = math.hypot(px - f.ferret.x_mm, py - f.ferret.y_mm)
		gap = math.hypot(px - fx, py - fy)
		# Why: relative closing — a toy drifting toward the ferret closes the gap as surely
		# as the ferret running at it, and must first cancel that drift before it can flee.
		closing = ((fvx - pvx) * (px - fx) + (fvy - pvy) * (py - fy)) / gap if gap > 1e-3 else 0.0
		return _Scene(f.host_time_ns * 1e-9, px, py, pvx, pvy, fx, fy, fvx, fvy, gap, gap_now, closing)

	def retune(self, cfg: EngageConfig) -> None:
		"""Swap the pursuer model and play parameters (keeps mode, counters, play state)."""
		self.cfg = cfg
		self.safe_gap = safe_gap_mm(cfg)
		# Why the cap: escape_room_mm is the travel the toy uses while the pursuer finishes
		# one lunge. Against a slow-accelerating pursuer (a Sphero, 0.49 m/s²) that is 1.3 m,
		# more than the whole travel, so the toy sat in 'recover' standing still 85% of a
		# run (3 Dec 2026). It never needs more room behind it than the lunge is long.
		self.escape_room = min(escape_room_mm(cfg), cfg.lunge_mm)

	# ---- modes

	def _choose_mode(self, s: _Scene, box: ArenaBounds) -> str:
		c = self.cfg
		self._note_catch(s)
		if s.t < self._hold_until:
			return "caught"
		self._note_approach(s)
		play_zone = self.safe_gap + c.tease_band_mm
		if self.approaches >= self.next_win and s.gap < play_zone + c.lure_beyond_mm:
			# Why a time limit: a pursuer that trails instead of striking (the Sphero's
			# follow variant) never takes the win, and the toy yielded for 89% of a run.
			if self.mode != "yield":
				self._yield_since = s.t
			if s.t - getattr(self, "_yield_since", s.t) < c.yield_max_s:
				return "yield"
			self.approaches = 0
			self.next_win = self.rng.randint(*c.win_every)
		# Why: leave before the ferret is inside the safe gap — a charge closes
		# closing × (loop delay + one control period) before the toy even starts.
		if s.gap - max(s.closing, 0.0) * (c.loop_delay_s + 0.1) - self._stop_mm(s) < self.safe_gap:
			return "evade"
		if s.gap > play_zone + c.lure_beyond_mm:
			return "lure"
		if self._room_away(s.px, s.py, s.fx, s.fy, box) < self.escape_room:
			return "recover"
		return "tease"

	def _stop_mm(self, s: _Scene) -> float:
		"""Distance the toy covers toward the ferret while cancelling its current drift
		toward it. Why: the safe gap assumes the toy flees from rest."""
		ux, uy = s.fx - s.px, s.fy - s.py
		n = math.hypot(ux, uy) or 1.0
		toward = max(0.0, (s.pvx * ux + s.pvy * uy) / n)
		return toward * toward / (2.0 * self.cfg.gantry_accel_mm_s2)

	def _note_catch(self, s: _Scene) -> None:
		c = self.cfg
		if s.gap_now > c.capture_mm * 1.5:
			# Why: a new catch only once the toy got clear; a toy that has not escaped yet
			# keeps evading rather than freezing again under an awake ferret.
			self._latched = False
		if s.gap_now >= c.capture_mm or s.t < self._hold_until or getattr(self, "_latched", False):
			return
		if self.mode == "yield":
			self.wins += 1
		else:
			self.unplanned_catches += 1
		self._latched = True
		self.approaches = 0
		self.next_win = self.rng.randint(*c.win_every)
		self._hold_until = s.t + c.caught_hold_s

	def _note_approach(self, s: _Scene) -> None:
		# Why: one approach = the ferret closing in on the play zone; counted once each.
		c = self.cfg
		near = s.gap < self.safe_gap + c.tease_band_mm + c.lure_beyond_mm
		if near and s.closing > c.approach_speed_mm_s and not self._approaching:
			self._approaching = True
			self.approaches += 1
		elif s.closing < 0.0 or not near:
			self._approaching = False

	# ---- commands

	def _command(self, s: _Scene, box: ArenaBounds) -> tuple[float, float]:
		c = self.cfg
		if self.mode == "caught":
			return 0.0, 0.0
		if self.mode == "yield":
			return self._yield(s, box)
		self._update_play(s.t)
		cap = {"evade": c.gantry_speed_mm_s, "recover": c.tease_speed_mm_s,
			"tease": c.tease_speed_mm_s, "lure": c.lure_speed_mm_s}[self.mode]
		cands = [(0.0, 0.0)] + [(math.cos(2 * math.pi * k / 16) * v, math.sin(2 * math.pi * k / 16) * v)
			for k in range(16) for v in (cap, cap * 0.5)]
		if self._last_v not in cands:
			cands.append(self._last_v)
		scored = [(self._score(s, v, box), v) for v in cands]
		best = max(sc for sc, _ in scored)
		# Why: keep going the same way while it is still near-best — re-picking every 20 ms
		# dithers and, at gantry acceleration, the toy never gets up to speed. Variety
		# comes from the play sub-behaviour switching, and from a random pick among
		# near-best moves only when the current one has fallen behind.
		if self.mode == "evade":
			# Why: when escaping, take the best move; keep the current one only while it
			# is nearly as good, so the toy commits instead of dithering.
			last = next((sc for sc, v in scored if v == self._last_v), -1e18)
			if self._last_mode == "evade" and last >= best - 10.0:
				return self._last_v
			return max(scored, key=lambda p: p[0])[1]
		near = [v for sc, v in scored if sc >= best - 25.0]
		if self._last_v in near and self._last_mode == self.mode and s.t >= self._play_switched + 1e-9:
			return self._last_v
		return self.rng.choice(near)

	def _yield(self, s: _Scene, box: ArenaBounds) -> tuple[float, float]:
		# Why: a planned win should look like a near miss — keep moving, just too slowly.
		ux, uy = s.px - s.fx, s.py - s.fy
		n = math.hypot(ux, uy) or 1.0
		ux, uy = ux / n, uy / n
		if _room(s.px, s.py, box) < 100.0:
			tx, ty = -uy, ux
			if tx * (box.cx - s.px) + ty * (box.cy - s.py) < 0:
				tx, ty = -tx, -ty
			ux, uy = tx, ty
		return ux * self.cfg.yield_speed_mm_s, uy * self.cfg.yield_speed_mm_s

	def _update_play(self, t: float) -> None:
		# Why: varied, prey-like play — the sub-behaviour and target gap drift at random.
		j = self._gap_jitter
		self._gap_jitter = max(-1.0, min(1.0, j - 0.05 * j + self.rng.gauss(0.0, 0.08)))
		if t < self._play_until:
			return
		self._play = self.rng.choices(["orbit", "jink", "freeze", "dart"], [4, 2, 1, 2])[0]
		dwell = (0.3, 0.8) if self._play == "freeze" else (0.4, 1.5)
		self._play_until = t + self.rng.uniform(*dwell)
		self._play_switched = t
		self._orbit = self.rng.choice((-1, 1))

	# ---- scoring

	def _rollout(self, s: _Scene, v: tuple[float, float], box: ArenaBounds, horizon: float,
			dt: float = 0.05):
		"""Toy path for a commanded velocity: current velocity until the loop delay has
		passed, then accelerate toward v at the gantry limit; clamped to travel."""
		c = self.cfg
		x, y, vx, vy, t, out = s.px, s.py, s.pvx, s.pvy, 0.0, []
		while t < horizon - 1e-9:
			t += dt
			if t > c.loop_delay_s:
				ex, ey = v[0] - vx, v[1] - vy
				e, a = math.hypot(ex, ey), c.gantry_accel_mm_s2 * dt
				if e > a:
					ex, ey = ex * a / e, ey * a / e
				vx, vy = vx + ex, vy + ey
			nx, ny = min(max(x + vx * dt, box.x_min), box.x_max), min(max(y + vy * dt, box.y_min), box.y_max)
			# Why: a rail stops the carriage dead; keep the model honest about walls.
			vx, vy = (vx if nx == x + vx * dt else 0.0), (vy if ny == y + vy * dt else 0.0)
			x, y = nx, ny
			out.append((t, x, y))
		return out

	def _margin(self, s: _Scene, path) -> tuple[float, float]:
		"""(smallest, mean) distance to a simulated chaser over the toy path.

		The chaser starts at the predicted ferret, steers at the toy as it was
		ferret_reaction_s ago, accelerates at the profile maximum, runs at burst speed for
		one lunge if it starts within lunge distance and at sustained speed otherwise.
		Why simulate instead of a reach disc: a disc reaches every direction at once, so a
		sideways dodge looks as bad as a corner; a homing chaser with a reaction delay is
		what a dodge actually beats. Mean as well as minimum so clearance is kept all
		along and the toy does not flee into a corner."""
		c = self.cfg
		x, y, vx, vy = s.fx, s.fy, s.fvx, s.fvy
		lunge_s = (c.lunge_mm / c.ferret_peak_mm_s + c.ferret_peak_mm_s / (2 * c.ferret_accel_mm_s2)
			if s.gap < c.lunge_mm else 0.0)
		m, tot, prev_t = 1e9, 0.0, 0.0
		prev_rel = (s.px - x, s.py - y)
		for t, tx, ty in path:
			dt = t - prev_t
			prev_t = t
			sx, sy = self._seen(s, path, t - c.ferret_reaction_s)
			cap = c.ferret_peak_mm_s if t < lunge_s else c.ferret_cruise_mm_s
			dx, dy = sx - x, sy - y
			n = math.hypot(dx, dy) or 1.0
			ex, ey = dx / n * cap - vx, dy / n * cap - vy
			e, a = math.hypot(ex, ey), c.ferret_accel_mm_s2 * dt
			if e > a:
				ex, ey = ex * a / e, ey * a / e
			vx, vy = vx + ex, vy + ey
			x, y = x + vx * dt, y + vy * dt
			rel = (tx - x, ty - y)
			# Why: closest approach along the step, not just at its end — toy and chaser
			# close at ~2 m/s, so a path straight through the ferret would otherwise pass
			# between samples and look safe.
			d = _closest(prev_rel, rel) - c.capture_mm - c.toy_error_mm
			prev_rel = rel
			m, tot = min(m, d), tot + min(d, 300.0)
		return m, tot / max(len(path), 1)

	@staticmethod
	def _seen(s: _Scene, path, t: float) -> tuple[float, float]:
		if t <= 0.0:
			return s.px + s.pvx * t, s.py + s.pvy * t
		for pt, x, y in path:
			if pt >= t:
				return x, y
		return path[-1][1], path[-1][2]

	def _room_away(self, x: float, y: float, fx: float, fy: float, box: ArenaBounds) -> float:
		"""Travel left in the direction straight away from the ferret (the next escape)."""
		ux, uy = x - fx, y - fy
		n = math.hypot(ux, uy) or 1.0
		ux, uy = ux / n, uy / n
		lim = []
		for p, u, lo, hi in ((x, ux, box.x_min, box.x_max), (y, uy, box.y_min, box.y_max)):
			if u > 1e-6:
				lim.append((hi - p) / u)
			elif u < -1e-6:
				lim.append((lo - p) / u)
		return min(lim) if lim else 1e9

	def _score(self, s: _Scene, v: tuple[float, float], box: ArenaBounds) -> float:
		c = self.cfg
		if self.mode == "evade":
			path = self._rollout(s, v, box, c.evade_horizon_s)
			_, ex, ey = path[-1]
			worst, mean = self._margin(s, path)
			away = self._room_away(ex, ey, s.fx, s.fy, box)
			# Why: surviving dominates; room for the next escape only breaks ties — a full-
			# speed escape always meets a rail inside the horizon in this small travel.
			return 20.0 * min(worst, 0.0) + min(worst, 300.0) + 0.5 * mean + 0.5 * min(away - self.escape_room, 0.0)
		path = self._rollout(s, v, box, c.horizon_s)
		_, ex, ey = path[-1]
		gap_end = math.hypot(ex - s.fx, ey - s.fy)
		room_pen = min(self._room_away(ex, ey, s.fx, s.fy, box) - self.escape_room, 0.0)
		too_close = min(gap_end - self.safe_gap - 0.5 * c.tease_band_mm, 0.0) * 10.0
		if self.mode == "recover":
			# Why: slide sideways round the ferret to open space, never closer to it.
			return room_pen - abs(gap_end - self._target_gap()) + too_close
		if self.mode == "lure":
			return -abs(gap_end - (self.safe_gap + 0.5 * c.tease_band_mm)) + too_close + 0.5 * room_pen
		return -abs(gap_end - self._target_gap()) + too_close + room_pen + self._play_bonus(s, ex, ey)

	def _target_gap(self) -> float:
		band = self.cfg.tease_band_mm
		if self._play == "dart":
			return self.safe_gap + band
		return self.safe_gap + band * (0.5 + 0.5 * self._gap_jitter)

	def _play_bonus(self, s: _Scene, ex: float, ey: float) -> float:
		dx, dy = ex - s.px, ey - s.py
		disp = math.hypot(dx, dy)
		lx, ly = self._last_v
		ln = math.hypot(lx, ly)
		along = (dx * lx + dy * ly) / ln if ln > 1 else 0.0
		if self._play == "freeze":
			return -0.8 * disp
		if self._play == "jink":
			return -0.4 * along  # reward a change of direction
		ax, ay = s.px - s.fx, s.py - s.fy
		n = math.hypot(ax, ay) or 1.0
		tangential = self._orbit * (dx * -ay + dy * ax) / n
		bonus = 0.8 * tangential if self._play == "orbit" else 0.3 * disp
		return bonus + 0.15 * along  # mild preference to keep going the same way
