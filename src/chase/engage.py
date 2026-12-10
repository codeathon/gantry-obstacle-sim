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
	yield    planned win (every 5–8 approaches) → slow down and stop, let it catch the toy
	caught   toy was caught → hold still briefly, then carry on

Hard rules, applied to every command after the mode has picked it (_safe), whatever the
mode: the toy never moves toward the ferret faster than approach_gain × (gap − clearance)
(so it stops short of the clearance); its own motion never carries it past or across the
ferret's path inside the clearance faster than slow_mm_s; it never drives into a travel
limit. Why: a toy darting at or across a ferret at speed can hit it (rig owner, 4 Dec
2026: "an absolute no"); a catch only ever happens on a slowed or stopped toy.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from chase.bounds import ArenaBounds, bounds_from_size
from chase.decision import ChaseDecision
from vision.tracking_frame import TrackingFrame, TrialPhase


APPROACH_CLOSE_MM = 100.0  # an approach counts once the ferret has closed this much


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
	yield_speed_mm_s: float = 80.0
	# Hard safety rules (see module docstring). clearance_mm None → capture_mm + 50.
	clearance_mm: float | None = None
	approach_gain_per_s: float = 1.5  # toward-ferret speed allowed per mm of gap beyond clearance
	slow_mm_s: float = 80.0  # fastest the toy may pass the ferret inside the clearance
	cross_horizon_s: float = 0.6  # look-ahead for passing / crossing the ferret's path
	edge_mm: float = 30.0  # no motion into a travel limit within this distance
	# Why full gantry speed: capping escapes at 900 mm/s let a P43 kit catch 15.5/min
	# against 8.5 in the harness (tools/policy_eval.py). Fast moves happen only when the
	# ferret is close and coming (evade); every other mode is gentle, slow and smooth.
	evade_speed_mm_s: float = 1400.0
	turn_rate_deg_s: float = 120.0  # above slow_mm_s the heading turns no faster than this
	concede_mm: float = 60.0  # best escape still loses by this much → stop and let it win
	give_way: bool = True  # False: never stop to concede; keep running (Sphero, 9 Dec 2026)
	# Why two accelerations (4 Dec 2026): the toy moves gently unless a ferret close by is
	# coming at it — only then does it use the gantry's full acceleration to get away.
	gentle_accel_mm_s2: float = 800.0
	urgent_closing_mm_s: float = 300.0  # ferret closing at least this fast …
	urgent_gap_extra_mm: float = 100.0  # … inside lunge distance + this → urgent
	win_every: tuple[int, int] = (5, 8)  # a planned win after this many approaches
	caught_hold_s: float = 1.5
	yield_max_s: float = 4.0  # a planned win the pursuer does not take ends after this
	approach_speed_mm_s: float = 200.0  # closing faster than this counts as an approach
	horizon_s: float = 0.4
	evade_horizon_s: float = 0.8  # long enough to see a corner coming
	# Not measured (profile _not_measured): how stale the toy position a chasing ferret
	# steers by is. 0.1 s is the fast end of the 80–200 ms literature range.
	ferret_reaction_s: float = 0.1
	# Play: orbit 3 : freeze this. Why settable: a Sphero is slow to start rolling again
	# after a freeze (0.3–0.45 s lag, ~0.6 m/s²), so for it the stop costs the next escape.
	freeze_weight: float = 1.0
	# Orbit style (9 Dec 2026, from a phone-driven Sphero video the ferret chased hard): None
	# = the classic modes above. Set → near the ferret the toy circles it at this centroid
	# gap, at the ferret's own speed + orbit_extra, between orbit_min and orbit_max; it
	# runs when the ferret comes at it, and comes closer slowly when it is far. The hard
	# rules (_safe) still apply to every command.
	orbit_radius_mm: float | None = None
	orbit_extra_mm_s: float = 150.0
	orbit_min_mm_s: float = 200.0
	orbit_max_mm_s: float = 560.0
	orbit_gain_per_s: float = 2.0  # radial correction toward the circle, per mm off it
	orbit_hold_s: tuple[float, float] = (1.5, 4.0)  # keep one circling direction this long
	orbit_wall_mm: float = 120.0
	orbit_slow_band_mm: float = 0.0  # within clearance + this, slow toward slow_mm_s (0 = off)
	# Provoke (orbit style, 9 Dec 2026): when the ferret has not chased for provoke_idle_s,
	# the ball comes up to its nose, lingers, then darts away. Why: in the phone-driven video
	# chases began after the ball came to ~110 mm and then left at ~300 mm/s (20 onsets).
	provoke: bool = False
	provoke_idle_s: float = 1.5
	provoke_near_mm: float = 130.0  # approach to this centroid gap (rule 1 stops it at clearance)
	provoke_approach_mm_s: float = 275.0
	provoke_brake_per_s: float = 2.0  # approach speed near the nose: 80 + this × mm still to go
	provoke_approach_max_s: float = 4.0  # give up an approach that has not got there
	provoke_linger_s: tuple[float, float] = (0.3, 1.0)
	provoke_dart_mm_s: tuple[float, float] = (350.0, 550.0)
	provoke_dart_s: tuple[float, float] = (1.0, 2.0)
	provoke_rest_s: tuple[float, float] = (0.5, 1.5)  # circling before the next provoke
	# Escalation (rig owner, 10 Dec 2026): a ferret showing no interest for provoke_idle_s
	# first gets a gentle lure — the ball creeps in to gentle_near_mm and circles slowly —
	# for gentle_s; still no interest → the provoke cycle above, repeated until it comes.
	# Interest (ferret moving toward the ball) → back to orbit, with a speed burst.
	escalate: bool = False
	gentle_s: tuple[float, float] = (5.0, 8.0)
	gentle_near_mm: float = 250.0
	gentle_mm_s: float = 120.0
	interest_mm_s: float = 80.0  # ferret speed …
	interest_toward_mm_s: float = 60.0  # … and this much toward the ball = interested
	boost_s: float = 1.0  # after interest shows: circle at least boost_mm_s this long
	boost_mm_s: float = 450.0
	# Lure–chase (rig owner, 10 Dec 2026; the 'lure_chase' prey style): watch the ferret all
	# the time. Moving toward the ball → chase: break away at full speed, then circle fast.
	# Anything else (away, still, sideways) → lure: a ramp from gentle to bold over
	# lure_ramp_s — closer (lure_far → lure_near) and faster (lure_slow → lure_fast).
	lure_chase: bool = False
	lure_ramp_s: float = 6.0
	lure_far_mm: float = 250.0
	lure_near_mm: float = 130.0
	lure_slow_mm_s: float = 120.0
	lure_fast_mm_s: float = 450.0
	chase_break_s: float = 0.6  # straight away from the ferret at full speed, then circle
	chase_floor_mm_s: float = 450.0  # circling in a chase never slower than this
	chase_hold_s: float = 1.0  # stay in chase this long after the ferret last came toward it
	# Chase distance cap (rig owner, 10 Dec 2026): beyond this the ball ends any break-away,
	# slows to the ferret's own speed and curves back toward the orbit radius. Why: in the
	# second phone-driven video chasing fell from 66% of frames at 300–400 mm to 22% at
	# 400–500, and the one chase the ball outran (710 vs 410 mm/s) ended at ~440 mm.
	chase_max_gap_mm: float = 380.0
	chase_match_min_mm_s: float = 150.0  # beyond the cap, never slower than this
	# Front lure (rig owner, 10 Dec 2026): with the ferret's nose known (policy.head, set by the
	# session from the tracker), the lure works in front of the nose — the ball sweeps across
	# it ±front_sweep_deg, at the lure's ramping distance and speed — instead of circling the
	# body, which put the ball behind the ferret 75% of the time. A ball further than
	# front_side_deg from the nose's line goes round the body (never across the back) to the
	# front first. Why: in the 10:23 video the ferret chased in the next 0.5 s 81% of the time
	# after a moving ball ahead of its nose, 25% after one behind it, and retreated 4× as often.
	front_lure: bool = False
	front_sweep_deg: float = 40.0
	front_sweep_s: float = 2.5  # one sweep left–right–left
	front_side_deg: float = 100.0  # flip direction when the path ahead comes this close to a wall
	seed: int | None = None

	@property
	def clearance(self) -> float:
		return self.clearance_mm if self.clearance_mm is not None else self.capture_mm + 50.0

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


def _approach(rx: float, ry: float, wx: float, wy: float, horizon: float) -> float:
	"""Closest distance over [0, horizon] for relative position r moving at w."""
	w2 = wx * wx + wy * wy
	t = 0.0 if w2 < 1e-9 else min(max(-(rx * wx + ry * wy) / w2, 0.0), horizon)
	return math.hypot(rx + wx * t, ry + wy * t)


CHASE_RUN_MM_S = 150.0  # ferret speed …
CHASE_TOWARD_MM_S = 100.0  # … and this much of it toward the ball = chasing


def ferret_chasing(fx: float, fy: float, fvx: float, fvy: float, bx: float, by: float) -> bool:
	"""Live chase test: the ferret runs (> CHASE_RUN_MM_S) with > CHASE_TOWARD_MM_S of it
	toward the ball. Why these: the thresholds that found the chases in the phone-driven video
	(9 Dec 2026). Centroid only: it cannot see where the ferret looks."""
	g = math.hypot(bx - fx, by - fy) or 1.0
	toward = (fvx * (bx - fx) + fvy * (by - fy)) / g
	return math.hypot(fvx, fvy) > CHASE_RUN_MM_S and toward > CHASE_TOWARD_MM_S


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
		self._best_worst = -1e9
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
		vx, vy = self._safe(s, self._command(s, box), box)
		# Ramp at the mode's acceleration, then the hard rules again (they only ever slow).
		vx, vy = self._safe(s, self._ramp(s, vx, vy), box)
		self._last_v, self._last_mode, self._last_t = (vx, vy), self.mode, s.t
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
		# Why stay once yielding: the entry test sits on the lure boundary, and on the rig
		# (4 Dec 2026) the toy flipped lure <-> yield 62 times in a minute, restarting the
		# yield clock each time so it never timed out.
		if self.mode == "yield" and s.t - getattr(self, "_yield_since", s.t) < c.yield_max_s:
			return "yield"
		if c.orbit_radius_mm is not None and not (self.approaches >= self.next_win and s.gap < play_zone + c.lure_beyond_mm):
			return self._orbit_mode(s)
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

	def _orbit_mode(self, s: _Scene) -> str:
		"""Orbit style: evade a ferret coming fast, lure one that is far, else circle it.
		Why these thresholds: in the phone-driven video the ball circled at ~260 mm and ran
		(away at ~330 mm/s) when the ferret closed at > 300 mm/s from ~300 mm."""
		c = self.cfg
		r = c.orbit_radius_mm
		if c.lure_chase:
			return self._lure_chase_mode(s)
		if self._ferret_chasing(s) or (c.escalate and self._ferret_interested(s)):
			self._on_interest(s)
		if s.closing >= c.urgent_closing_mm_s and s.gap < r + c.tease_band_mm:
			self._provoke = None
			return "evade"
		stage = self._lure_stage(s) if c.escalate else "provoke"
		if stage == "gentle":
			return "gentle"
		if stage == "provoke" and c.provoke and self._provoke_step(s):
			return "provoke"
		if s.gap > r + c.lure_beyond_mm:
			return "lure"
		return "orbit"

	@staticmethod
	def _ferret_chasing(s: _Scene) -> bool:
		"""Ferret running (> 150 mm/s) and > 100 mm/s of it toward the ball (the video's test)."""
		return ferret_chasing(s.fx, s.fy, s.fvx, s.fvy, s.px, s.py)

	def _lure_chase_mode(self, s: _Scene) -> str:
		"""'chase' while the ferret comes toward the ball (and chase_hold_s after), else
		'lure'; 'evade' when it closes fast and near (the hard escape, as in orbit style)."""
		c = self.cfg
		state = getattr(self, "_lc_state", None)
		if self._ferret_interested(s):
			self._last_toward_t = s.t
		if s.t - getattr(self, "_last_toward_t", -1e9) < c.chase_hold_s:
			if state != "chase":
				self._chase_t0, self._lc_state = s.t, "chase"
			if s.closing >= c.urgent_closing_mm_s and s.gap < c.orbit_radius_mm + c.tease_band_mm:
				return "evade"
			return "chase"
		if state != "lure":
			self._lure_t0, self._lc_state = s.t, "lure"  # the ramp starts from gentle each time
		return "lure"

	def _lure_chase_cmd(self, s: _Scene, box: ArenaBounds) -> tuple[float, float]:
		"""Lure: circle at a radius and speed that ramp from gentle to bold. Chase: straight
		away at full speed for chase_break_s, then circle at orbit radius, fast."""
		c = self.cfg
		top = c.gantry_speed_mm_s
		if self.mode == "lure":
			k = min(max((s.t - getattr(self, "_lure_t0", s.t)) / max(c.lure_ramp_s, 1e-3), 0.0), 1.0)
			radius = c.lure_far_mm + k * (c.lure_near_mm - c.lure_far_mm)
			speed = c.lure_slow_mm_s + k * (c.lure_fast_mm_s - c.lure_slow_mm_s)
			head = getattr(self, "head", None) if c.front_lure else None
			if head is not None:
				return self._front(s, box, head, radius, speed)
			return self._ring(s, box, radius, speed)
		far = s.gap_now > c.chase_max_gap_mm
		if far:
			self._chase_t0 = -1e9  # the break-away is over once the cap is reached
		if s.t - getattr(self, "_chase_t0", -1e9) < c.chase_break_s:
			ux, uy = s.px - s.fx, s.py - s.fy
			g = math.hypot(ux, uy) or 1.0
			ux, uy = ux / g, uy / g
			if _room(s.px + ux * 150.0, s.py + uy * 150.0, box) < c.orbit_wall_mm:
				d = self._orbit_dir(s, box, ux, uy, top)
				ux, uy = -uy * d, ux * d  # wall behind the ball: break away sideways instead
			return ux * top, uy * top
		fsp = math.hypot(s.fvx, s.fvy)
		speed = min(max(fsp + c.orbit_extra_mm_s, c.chase_floor_mm_s), c.orbit_max_mm_s, top)
		if far:
			speed = min(speed, max(fsp, c.chase_match_min_mm_s))  # hold the gap; the ring pulls it in
		return self._ring(s, box, c.orbit_radius_mm, speed)

	def _front(self, s: _Scene, box: ArenaBounds, head, radius: float, speed: float) -> tuple[float, float]:
		"""Lure in front of the nose. head = (nose, body centre), mm, as tracked (not predicted):
		the nose is moved by the same lag prediction as the body. Ball in front → steer to a point
		radius ahead of the nose, swept ±front_sweep_deg; ball to the side or behind → circle the
		body toward the front, at least as far out as it is now."""
		c = self.cfg
		(nx, ny), (cx, cy) = head
		hx, hy = nx - cx, ny - cy
		hl = math.hypot(hx, hy)
		if hl < 20.0:
			return self._ring(s, box, radius, speed)  # no usable heading
		hx, hy = hx / hl, hy / hl
		nx, ny = nx + (s.fx - cx), ny + (s.fy - cy)  # predicted nose
		bx, by = s.px - nx, s.py - ny
		ang = math.atan2(hx * by - hy * bx, hx * bx + hy * by)  # ball's bearing off the nose line
		if abs(ang) > math.radians(c.front_side_deg):
			# Round the side it is on, toward the front: d turns the bearing toward the heading.
			ux, uy = s.px - s.fx, s.py - s.fy
			g = math.hypot(ux, uy) or 1.0
			d = 1 if (hx * uy - hy * ux) < 0 else -1  # +1 turns the bearing up toward 0 (the front)
			ux, uy = ux / g, uy / g
			out = max(0.0, c.orbit_gain_per_s * (max(radius, c.orbit_radius_mm) - g))
			vx, vy = -uy * d * speed + ux * out, ux * d * speed + uy * out
			n = math.hypot(vx, vy) or 1.0
			return vx * speed / n, vy * speed / n
		sweep = math.radians(c.front_sweep_deg) * math.sin(2.0 * math.pi * s.t / max(c.front_sweep_s, 0.1))
		tx = nx + radius * (hx * math.cos(sweep) - hy * math.sin(sweep))
		ty = ny + radius * (hx * math.sin(sweep) + hy * math.cos(sweep))
		tx = min(max(tx, box.x_min + c.orbit_wall_mm), box.x_max - c.orbit_wall_mm)
		ty = min(max(ty, box.y_min + c.orbit_wall_mm), box.y_max - c.orbit_wall_mm)
		dx, dy = tx - s.px, ty - s.py
		dist = math.hypot(dx, dy) or 1.0
		sp = min(speed, 3.0 * dist)  # Why 3/s: settle on the moving target without overshoot
		return dx / dist * sp, dy / dist * sp

	def _ring(self, s: _Scene, box: ArenaBounds, radius: float, speed: float) -> tuple[float, float]:
		"""Circle the ferret at radius and speed (direction held / flipped by _orbit_dir)."""
		c = self.cfg
		ux, uy = s.px - s.fx, s.py - s.fy
		g = math.hypot(ux, uy) or 1.0
		ux, uy = ux / g, uy / g
		d = self._orbit_dir(s, box, ux, uy, speed)
		radial = max(-speed, min(speed, c.orbit_gain_per_s * (radius - g)))  # + = outward
		vx, vy = -uy * d * speed + ux * radial, ux * d * speed + uy * radial
		n = math.hypot(vx, vy) or 1.0
		return vx * speed / n, vy * speed / n

	def _ferret_interested(self, s: _Scene) -> bool:
		"""Ferret moving toward the ball (softer than chasing: a walk toward it counts)."""
		c = self.cfg
		g = s.gap or 1.0
		toward = (s.fvx * (s.px - s.fx) + s.fvy * (s.py - s.fy)) / g
		return math.hypot(s.fvx, s.fvy) > c.interest_mm_s and toward > c.interest_toward_mm_s

	def _on_interest(self, s: _Scene) -> None:
		"""The ferret came: end any lure; if the ball was luring, burst into the chase.
		Why the burst (rig owner, 10 Dec 2026): a slow ball must speed up once the ferret comes."""
		if getattr(self, "_idle_stage", None) is not None or getattr(self, "_provoke", None) is not None:
			self._boost_until = s.t + self.cfg.boost_s
		self._last_chase_t, self._provoke, self._idle_stage = s.t, None, None

	def _lure_stage(self, s: _Scene) -> str | None:
		"""No interest for provoke_idle_s → 'gentle' for gentle_s, then 'provoke' until the
		ferret comes (None while it is interested or within provoke_idle_s of it)."""
		c = self.cfg
		idle = s.t - getattr(self, "_last_chase_t", -1e9)
		if idle < c.provoke_idle_s:
			self._idle_stage = None
			return None
		if getattr(self, "_idle_stage", None) is None:
			self._idle_stage = s.t + self.rng.uniform(*c.gentle_s)  # gentle ends here
			self._provoke_rest = -1.0
		return "gentle" if s.t < self._idle_stage else "provoke"

	def _provoke_step(self, s: _Scene) -> bool:
		"""Advance the provoke cycle (approach → linger → dart → rest); True while it drives."""
		c, rng = self.cfg, self.rng
		pv = getattr(self, "_provoke", None)
		if pv is None:
			idle_ok = c.escalate or s.t - getattr(self, "_last_chase_t", -1e9) >= c.provoke_idle_s
			if not idle_ok or s.t < getattr(self, "_provoke_rest", -1.0):
				return False
			# Why a random side: come at the ferret from a new angle each time, not head-on.
			self._provoke = pv = {"phase": "approach", "until": s.t + c.provoke_approach_max_s,
				"side": rng.uniform(-40.0, 40.0)}
		if pv["phase"] == "approach" and (s.gap_now <= c.provoke_near_mm + 20.0 or s.t >= pv["until"]):
			pv.update(phase="linger", until=s.t + rng.uniform(*c.provoke_linger_s))
		elif pv["phase"] == "linger" and s.t >= pv["until"]:
			pv.update(phase="dart", until=s.t + rng.uniform(*c.provoke_dart_s),
				speed=rng.uniform(*c.provoke_dart_mm_s), turn=rng.uniform(-35.0, 35.0))
		elif pv["phase"] == "dart" and s.t >= pv["until"]:
			self._provoke = None
			# Why rest: circle a while so a ferret that did not bite sees prey, not a loop.
			self._provoke_rest = s.t + rng.uniform(*c.provoke_rest_s)
			if not c.escalate:
				self._last_chase_t = s.t  # the idle clock starts again after each provoke
			return False
		return True

	def _provoke_cmd(self, s: _Scene, box: ArenaBounds) -> tuple[float, float]:
		c, pv = self.cfg, self._provoke
		ux, uy = s.px - s.fx, s.py - s.fy
		g = math.hypot(ux, uy) or 1.0
		ux, uy = ux / g, uy / g
		if pv["phase"] == "approach":
			a = math.radians(pv["side"])
			bx, by = ux * math.cos(a) - uy * math.sin(a), ux * math.sin(a) + uy * math.cos(a)
			tx, ty = s.fx + bx * c.provoke_near_mm, s.fy + by * c.provoke_near_mm
			dx, dy = tx - s.px, ty - s.py
			d = math.hypot(dx, dy) or 1.0
			# Why slow at the end: arrive, don't ram; the hard rules slow it further.
			sp = min(c.provoke_approach_mm_s, 80.0 + c.provoke_brake_per_s * d)
			return dx / d * sp, dy / d * sp
		if pv["phase"] == "linger":
			# A small side-to-side wiggle in front of the nose (2 Hz, 100 mm/s).
			w = 100.0 if int(s.t * 4) % 2 else -100.0
			return -uy * w, ux * w
		a = math.radians(pv["turn"])
		vx, vy = ux * math.cos(a) - uy * math.sin(a), ux * math.sin(a) + uy * math.cos(a)
		if _room(s.px + vx * 150.0, s.py + vy * 150.0, box) < c.orbit_wall_mm:
			vx, vy = -uy, ux  # along the wall, toward open floor
			if vx * (box.cx - s.px) + vy * (box.cy - s.py) < 0:
				vx, vy = -vx, -vy
		return vx * pv["speed"], vy * pv["speed"]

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

	def caught(self, t: float) -> None:
		"""A catch seen from outside the policy. Why: when a ferret holds the Sphero the ball
		merges into the animal's blob and is not tracked, so _note_catch never sees the gap
		close; the prey session reports it, and the toy then holds still as after any catch."""
		if getattr(self, "_latched", False) or t < self._hold_until:
			return
		if self.mode == "yield":
			self.wins += 1
		else:
			self.unplanned_catches += 1
		self._latched = True
		self.approaches = 0
		self.next_win = self.rng.randint(*self.cfg.win_every)
		self._hold_until = t + self.cfg.caught_hold_s

	def _note_approach(self, s: _Scene) -> None:
		# Why: one approach = the ferret closing in on the play zone; counted once each, and
		# only once it has actually closed APPROACH_CLOSE_MM. Counting on closing speed alone
		# let tracking noise count 115 approaches in a minute on the rig (4 Dec 2026), so the
		# 'let it win' mode came round constantly and filled 84% of the run.
		c = self.cfg
		near = s.gap < self.safe_gap + c.tease_band_mm + c.lure_beyond_mm
		if not near or s.closing < 0.0:
			self._approaching, self._approach_gap = False, None
			return
		if s.closing > c.approach_speed_mm_s and getattr(self, "_approach_gap", None) is None:
			self._approach_gap = s.gap
		start = getattr(self, "_approach_gap", None)
		if start is not None and not self._approaching and start - s.gap >= APPROACH_CLOSE_MM:
			self._approaching = True
			self.approaches += 1

	# ---- commands

	def _command(self, s: _Scene, box: ArenaBounds) -> tuple[float, float]:
		c = self.cfg
		if self.mode == "caught":
			return 0.0, 0.0
		if self.mode == "yield":
			return self._yield(s, box)
		if c.lure_chase and self.mode in ("lure", "chase"):
			return self._lure_chase_cmd(s, box)
		if self.mode == "provoke":
			return self._provoke_cmd(s, box)
		if self.mode in ("orbit", "lure", "gentle") and c.orbit_radius_mm is not None:
			return self._circle(s, box)
		self._update_play(s.t)
		cap = {"evade": min(c.evade_speed_mm_s, c.gantry_speed_mm_s), "recover": c.tease_speed_mm_s,
			"tease": c.tease_speed_mm_s, "lure": c.lure_speed_mm_s}[self.mode]
		cands = [(0.0, 0.0)] + [(math.cos(2 * math.pi * k / 16) * v, math.sin(2 * math.pi * k / 16) * v)
			for k in range(16) for v in (cap, cap * 0.5)]
		# Why filter before scoring: the planner then only weighs moves the hard rules allow,
		# instead of picking an illegal one that the filter would cut to something worse.
		self._best_worst = -1e9
		cands = list(dict.fromkeys(self._safe(s, v, box) for v in cands))
		last_v = self._safe(s, self._last_v, box)
		if last_v not in cands:
			cands.append(last_v)
		scored = [(self._score(s, v, box), v) for v in cands]
		best_sc, best_v = max(scored, key=lambda p: p[0])
		# Why not right after a catch: there the ferret is on the toy and holds it; the
		# toy must slip away, or it concedes again and again and never leaves contact.
		incoming = s.gap_now > 1.5 * c.capture_mm and s.t > self._hold_until + 2.0
		if c.give_way and self.mode == "evade" and incoming and self._best_worst < -c.concede_mm:
			# Why: no move escapes the lunge; a dash would only end in contact at speed.
			# Slow to a stop instead, the same as a planned win (4 Dec 2026 rules).
			self.mode = "concede"
			return 0.0, 0.0
		# Why keep the current move while near-best: re-picking every frame dithers and, at
		# gantry acceleration, the toy never gets anywhere. Why no random pick (removed 4 Dec
		# 2026): toy motion should be simple and legible; variety comes from the play
		# sub-behaviour switching every few seconds.
		keep = 10.0 if self.mode == "evade" else 25.0
		last_sc = next((sc for sc, v in scored if v == last_v), -1e18)
		if self._last_mode == self.mode and last_sc >= best_sc - keep and s.t > self._play_switched + 1e-9:
			return last_v
		return best_v

	def _circle(self, s: _Scene, box: ArenaBounds) -> tuple[float, float]:
		"""Circle the ferret at orbit_radius_mm (lure: head for the circle at lure speed).
		Why speed follows the ferret: in the phone video the ball ran ~130 mm/s with the
		ferret idle, ~280 / 460 / 570 mm/s with it at 100–250 / 250–500 / > 500 mm/s."""
		c = self.cfg
		ux, uy = s.px - s.fx, s.py - s.fy
		g = math.hypot(ux, uy) or 1.0
		ux, uy = ux / g, uy / g
		radius = c.gentle_near_mm if self.mode == "gentle" else c.orbit_radius_mm
		if self.mode == "lure":
			speed = c.lure_speed_mm_s
		elif self.mode == "gentle":
			speed = c.gentle_mm_s
		else:
			fsp = math.hypot(s.fvx, s.fvy)
			speed = min(max(fsp + c.orbit_extra_mm_s, c.orbit_min_mm_s), c.orbit_max_mm_s, c.gantry_speed_mm_s)
			# Why: a ferret this close gets the ball slow (rig owner, 4 Dec 2026: catches
			# only on a slowed toy); the speed falls off over orbit_slow_band_mm.
			near = (g - c.clearance) / max(c.orbit_slow_band_mm, 1.0)
			speed = max(min(speed, c.slow_mm_s + (speed - c.slow_mm_s) * max(near, 0.0)), 0.0)
			if s.t < getattr(self, "_boost_until", -1.0):
				speed = max(speed, min(c.boost_mm_s, c.gantry_speed_mm_s))
		d = self._orbit_dir(s, box, ux, uy, speed)
		radial = max(-speed, min(speed, c.orbit_gain_per_s * (radius - g)))  # + = outward
		vx, vy = -uy * d * speed + ux * radial, ux * d * speed + uy * radial
		n = math.hypot(vx, vy) or 1.0
		return vx * speed / n, vy * speed / n

	def _orbit_dir(self, s: _Scene, box: ArenaBounds, ux: float, uy: float, speed: float) -> int:
		"""Circling direction (+1/−1): held for orbit_hold_s, flipped early at a wall.
		Why: the human driver kept one direction ~1–3 s and reversed at walls (zig-zag)."""
		c = self.cfg
		if s.t >= getattr(self, "_orbit_until", -1.0):
			self._orbit = self.rng.choice((-1, 1))
			self._orbit_until = s.t + self.rng.uniform(*c.orbit_hold_s)
		look = max(speed, 200.0) * 0.6
		ax, ay = s.px - uy * self._orbit * look, s.py + ux * self._orbit * look
		if _room(ax, ay, box) < c.orbit_wall_mm and _room(s.px + uy * self._orbit * look,
				s.py - ux * self._orbit * look, box) > _room(ax, ay, box):
			self._orbit = -self._orbit
			self._orbit_until = s.t + self.rng.uniform(*c.orbit_hold_s)
		return self._orbit

	def _yield(self, s: _Scene, box: ArenaBounds) -> tuple[float, float]:
		# Why: a planned win is the toy slowing down and letting the ferret have it —
		# drift away slowly, and stop altogether once the ferret is near.
		if s.gap < 2.0 * self.cfg.clearance:
			return 0.0, 0.0
		return self._away(s, box, self.cfg.yield_speed_mm_s)

	def _away(self, s: _Scene, box: ArenaBounds, speed: float) -> tuple[float, float]:
		"""Straight away from the ferret at speed; along the wall (toward the middle) near one."""
		ux, uy = s.px - s.fx, s.py - s.fy
		n = math.hypot(ux, uy) or 1.0
		ux, uy = ux / n, uy / n
		if _room(s.px, s.py, box) < 100.0:
			tx, ty = -uy, ux
			if tx * (box.cx - s.px) + ty * (box.cy - s.py) < 0:
				tx, ty = -tx, -ty
			ux, uy = tx, ty
		return ux * speed, uy * speed

	def _safe(self, s: _Scene, v: tuple[float, float], box: ArenaBounds) -> tuple[float, float]:
		"""The hard rules (module docstring). Only ever slows or removes motion."""
		c = self.cfg
		vx, vy = self._turn_limit(s, *v)
		# Travel limits: no motion into a rail.
		if (s.px <= box.x_min + c.edge_mm and vx < 0) or (s.px >= box.x_max - c.edge_mm and vx > 0):
			vx = 0.0
		if (s.py <= box.y_min + c.edge_mm and vy < 0) or (s.py >= box.y_max - c.edge_mm and vy > 0):
			vy = 0.0
		dx, dy = s.fx - s.px, s.fy - s.py
		g = math.hypot(dx, dy)
		if g < 1e-6:
			return 0.0, 0.0
		ux, uy = dx / g, dy / g
		# Never toward the ferret faster than lets the toy stop short of the clearance.
		allow = min(max(0.0, c.approach_gain_per_s * (g - c.clearance)), c.lure_speed_mm_s)
		toward = vx * ux + vy * uy
		if toward > allow:
			vx, vy = vx - (toward - allow) * ux, vy - (toward - allow) * uy
		# Never pass or cross the ferret's path inside the clearance at speed: its own motion
		# must not bring it closer than standing still would.
		spd = math.hypot(vx, vy)
		if spd > c.slow_mm_s:
			moving = _approach(-dx, -dy, vx - s.fvx, vy - s.fvy, c.cross_horizon_s)
			still = _approach(-dx, -dy, -s.fvx, -s.fvy, c.cross_horizon_s)
			if moving < c.clearance and moving < still - 1.0:
				vx, vy = vx * c.slow_mm_s / spd, vy * c.slow_mm_s / spd
		return vx, vy

	def urgent(self, s: _Scene) -> bool:
		"""A ferret close by and coming at the toy fast: the only time to accelerate hard."""
		c = self.cfg
		# Why evade counts: it only triggers when the ferret is near enough that a lunge
		# could land (safe gap, closing speed and the loop delay) — that is the close,
		# coming-at-it case. Gentle acceleration there let a P30–35 kit catch 10/min.
		if self.mode == "evade":
			return True
		return s.closing >= c.urgent_closing_mm_s and s.gap < c.lunge_mm + c.urgent_gap_extra_mm

	def _accel(self, s: _Scene) -> float:
		c = self.cfg
		return c.gantry_accel_mm_s2 if self.urgent(s) else min(c.gentle_accel_mm_s2, c.gantry_accel_mm_s2)

	def _ramp(self, s: _Scene, vx: float, vy: float) -> tuple[float, float]:
		if self.urgent(s):
			return vx, vy  # Why: the gantry's own acceleration limit does the ramp at full rate
		lx, ly = self._last_v
		dt = min(max(s.t - getattr(self, "_last_t", s.t - 0.02), 0.0), 0.2)
		ex, ey = vx - lx, vy - ly
		e, a = math.hypot(ex, ey), self._accel(s) * dt
		if e <= a:
			return vx, vy
		return lx + ex * a / e, ly + ey * a / e

	def _turn_limit(self, s: _Scene, vx: float, vy: float) -> tuple[float, float]:
		"""Above slow_mm_s, turn the heading no faster than turn_rate_deg_s; a sharper turn
		is made by slowing to slow_mm_s first. Why: no fast circles or whip-around moves."""
		c = self.cfg
		lx, ly = self._last_v
		spd, lspd = math.hypot(vx, vy), math.hypot(lx, ly)
		# Why not when urgent: limiting the turn while a close ferret comes at it raised
		# P30–35 catches from 2 to 6.5/min in the harness; a sharp dodge is the point there.
		if spd <= c.slow_mm_s or lspd <= c.slow_mm_s or self.urgent(s):
			return vx, vy
		dt = min(max(s.t - getattr(self, "_last_t", s.t), 0.02), 0.2)
		turn = math.atan2(lx * vy - ly * vx, lx * vx + ly * vy)
		lim = math.radians(c.turn_rate_deg_s) * dt
		if abs(turn) <= lim:
			return vx, vy
		h = math.atan2(ly, lx) + math.copysign(lim, turn)
		sp = c.slow_mm_s if abs(turn) > math.pi / 2 else spd
		return sp * math.cos(h), sp * math.sin(h)

	def _update_play(self, t: float) -> None:
		# Why: varied, prey-like play — the sub-behaviour and target gap drift at random.
		j = self._gap_jitter
		self._gap_jitter = max(-1.0, min(1.0, j - 0.05 * j + self.rng.gauss(0.0, 0.08)))
		if t < self._play_until:
			return
		# Why only orbit and freeze, with long dwells (4 Dec 2026): toy motion should be
		# simple — circle at the play distance, or sit still — not a jinking blur.
		self._play = self.rng.choices(["orbit", "freeze"], [3.0, self.cfg.freeze_weight])[0]
		dwell = (1.0, 2.0) if self._play == "freeze" else (2.0, 4.0)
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
				e, a = math.hypot(ex, ey), self._accel(s) * dt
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
			self._best_worst = max(self._best_worst, worst)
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
