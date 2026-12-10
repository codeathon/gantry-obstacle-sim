"""The engagement policy retuned for a Sphero as the prey toy (the ferret chases the ball).

Why a preset and not a new policy: the hard safety rules, the play modes and the planned
wins of chase.engage are what the rig owner asked for (4 Dec 2026); only the toy changes.
What changes with it is everything the policy derives from the toy's response:

	loop_delay_s     camera frame → ball visibly rolling: BLE + spin-up, 0.3–0.45 s measured
	                 (Dec 2026), against ~0.05 s for the gantry. The policy already acts on
	                 where the ferret will be after this delay, so a longer delay = aim further
	                 ahead and leave earlier.
	gantry_*         the ball's calibrated top speed and acceleration (~0.65 m/s, ~0.6 m/s²)
	gentle accel     = the ball's own accel: it has nothing harder to give when urgent
	freeze           off by default: a stopped ball needs ~0.35 s + spin-up to move again
	tease/lure       slower than the gantry's so the ball keeps a little speed in hand

The ball can never out-run a lunge (ferret 8–10 m/s²), so the aim is not escape but a good
chase: stay in play distance, move away early, and let the ferret win every few approaches.
Defaults from tools/sphero_prey_eval.py (8 Dec 2026); see that tool's docstring.
"""

from __future__ import annotations

from dataclasses import replace

from chase.engage import EngageConfig

SPHERO_LAG_S = 0.35  # command → ball visibly moving (measured 0.3–0.45 s, Dec 2026)
SPHERO_TRACK_ERROR_MM = 20.0  # ball tracker centroid vs true centre (half a Mini, rounded)

# Tuned in simulation (tools/sphero_prey_eval.py, 8 Dec 2026, 2 seeds × 5 strategies × 3 age
# bands × 60 s); overridable from the command line. Against the gantry defaults these took
# bumps (ball rolling INTO the ferret at catch) from 22 to 0, catches with the ball still
# rolling fast from 37% to 17%, and time rolling at the ferret from 19 s to 1 s, for play
# time 30% → 22% (the ball now sits still longer under a ferret that has it). Play settings
# (band, lure distance, speeds, freeze) moved nothing beyond noise: a ferret that keeps
# chasing catches a ball this slow every ~4 s whatever it does.
PREY_DEFAULTS = {
	"tease_band_mm": 150.0,
	"lure_beyond_mm": 250.0,
	"tease_speed_mm_s": 250.0,
	"lure_speed_mm_s": 300.0,
	"win_every": (3, 5),
	"freeze_weight": 0.0,
	# Why 0.8: the ball takes ~0.35 s to react and ~1 s to stop from top speed, so it may
	# close on the ferret only slowly (1.5 gave 16 bumps against a P43 kit).
	"approach_gain_per_s": 0.8,
	# Why 0 (rig owner, 9 Dec 2026: "Don't wait on contact at all"): a contact is counted and
	# the ball carries on with what it was doing. Was 3 s (how long a ferret holds what it
	# caught). The hard rules still stop any move at or across the ferret at speed.
	"caught_hold_s": 0.0,
	# Why −50: give way (stop) once the best escape keeps less than 50 mm in hand, rather
	# than dash on and be caught rolling.
	"concede_mm": -50.0,
	# Looser hard rules for the ball (rig owner, 9 Dec 2026: "the ball is fairly harmless …
	# remove rules that cost engagement and play"). A 45 g Sphero cannot hurt the ferret the
	# way the gantry toy could; in the phone-driven video the ferret played on through 10
	# contacts where the ball rolled into it. Gantry defaults (chase.engage) are unchanged.
	"clearance_mm": 120.0,  # was capture + 50 = 166–206 mm: closer before rules 1–2 bite
	"approach_gain_per_s": 2.0,  # was 0.8: may close on the ferret 2 mm/s per mm of gap
	"slow_mm_s": 200.0,  # was 80: speed allowed when the path would pass inside clearance
	"cross_horizon_s": 0.3,  # was 0.6: look this far ahead for passing the ferret's path
	"give_way": False,  # was on: never stop dead when a charge cannot be escaped
	"turn_rate_deg_s": 720.0,  # was 120 (180 orbit): the ball's own spin limit, i.e. none
}


# Orbit style (9 Dec 2026): copied from a video of the rig owner driving the Sphero from
# the phone app, which the ferret chased far more than our classic modes. In that video
# (193 s, tracked at 25 fps): the ball sat at a median 291 mm from the ferret (centroids),
# circled it at ~260 mm and ~520 mm/s for 24% of the time, and the ferret was chasing in
# 65% of the circling frames against 33% in straight runs. Ball speed followed the ferret's
# (+~150 mm/s, up to ~570). Turning: median 111°/s, p75 177°/s at > 200 mm/s.
# What is NOT copied: the human rolled the ball into the ferret on 10 of 23 contacts; here
# the hard rules (chase.engage._safe) still stop any move at or across the ferret at speed.
ORBIT_STYLE = {
	"orbit_radius_mm": 260.0,
	"lure_speed_mm_s": 250.0,  # human, ferret > 400 mm away: ball ~110–270 mm/s
	"escalate": True,  # idle ferret: gentle lure 5–8 s, then provoke; interest → burst to orbit (10 Dec 2026)
	"provoke": True,  # come to the nose, linger, dart away when the ferret is idle (9 Dec 2026)
	# Why fast (rig owner, 9 Dec 2026: "ball moving fast equals more engagement"): darts and
	# circling run up to the ball's calibrated top (~600–640 mm/s); the human's 560 cap lifted.
	"provoke_dart_mm_s": (450.0, 620.0),
	"orbit_max_mm_s": 620.0,
	"yield_max_s": 2.0,  # planned win: slow down and let it catch for up to 2 s (was 4; rig owner, 9 Dec 2026)
}
# Lure–chase (10 Dec 2026, the rig owner's simplified policy): the orbit settings plus a
# two-state rule — ferret coming toward the ball → aggressive chase, anything else → a
# lure that ramps from gentle to bold. See EngageConfig.lure_chase.
# Why no planned wins: the rule is only "toward → chase, else lure"; a ball that stops to
# let the ferret win would break it (win_every so large it never comes).
NO_WINS = (10**9, 10**9)  # win_every that never comes (--no-wins)
LURE_CHASE_STYLE = {**ORBIT_STYLE, "lure_chase": True, "escalate": False, "provoke": False,
	"win_every": NO_WINS, "front_lure": True}  # front_lure: 10 Dec 2026, lure in front of the nose
PREY_STYLES = ("lure_chase", "orbit", "classic")


def sphero_prey_config(base: EngageConfig, max_speed_mm_s: float, max_accel_mm_s2: float,
		lag_s: float = SPHERO_LAG_S, style: str = "lure_chase", **overrides) -> EngageConfig:
	"""base: the ferret's numbers (profile, age band). Returns it with the ball as the toy.
	style: 'orbit' (default since 9 Dec 2026) or 'classic' (the 8 Dec play modes)."""
	if style not in PREY_STYLES:
		raise ValueError(f"style must be one of {PREY_STYLES}")
	kw = dict(PREY_DEFAULTS)
	if style == "orbit":
		kw.update(ORBIT_STYLE)
	elif style == "lure_chase":
		kw.update(LURE_CHASE_STYLE)
	kw.update(overrides)
	kw["tease_speed_mm_s"] = min(kw["tease_speed_mm_s"], max_speed_mm_s)
	kw["lure_speed_mm_s"] = min(kw["lure_speed_mm_s"], max_speed_mm_s)
	return replace(base, loop_delay_s=lag_s, toy_error_mm=SPHERO_TRACK_ERROR_MM,
		gantry_speed_mm_s=max_speed_mm_s, gantry_accel_mm_s2=max_accel_mm_s2,
		evade_speed_mm_s=max_speed_mm_s, gentle_accel_mm_s2=max_accel_mm_s2, **kw)
