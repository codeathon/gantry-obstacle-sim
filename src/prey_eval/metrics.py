"""Prey toy performance from one Sphero chase recording.

	states     which ChaseDecision.reason modes ran, how often, how long, which transitions
	response   prey_eval.response (camera → command → toy, per lunge / approach onset)
	accuracy   gap vs the policy's safe gap, catches, commanded vs encoder toy velocity,
	           the policy's ferret look-ahead vs where the Sphero really went
	emulator   prey_eval.fidelity (how ferret-like the stimulus was) + caps
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from prey_eval.engagement import engagement_metrics
from prey_eval.fidelity import fidelity_metrics
from prey_eval.response import response_metrics
from prey_eval.series import at_or_before, ferret_frames, frames, pct, running

MAX_FRAME_GAP_S = 0.1  # Why: time across a tracking dropout is not time at that gap


def state_metrics(rows: list[dict]) -> dict:
	run = running(rows)
	if len(run) < 2:
		return {"visited": [], "by_state": {}, "transitions": {}, "n_transitions": 0}
	time_by, entries, trans, dwell = Counter(), Counter(), Counter(), defaultdict(list)
	cur, since = None, 0.0
	for a, b in zip(run, run[1:]):
		reason = a["reason"]
		time_by[reason] += b["t_s"] - a["t_s"]
		if reason != cur:
			if cur is not None:
				trans[f"{cur}->{reason}"] += 1
				dwell[cur].append(a["t_s"] - since)
			cur, since = reason, a["t_s"]
			entries[reason] += 1
	dwell[cur].append(run[-1]["t_s"] - since)
	total = sum(time_by.values()) or 1.0
	by = {r: {"entries": entries[r], "time_s": round(time_by[r], 3), "share": round(time_by[r] / total, 4),
		"mean_dwell_s": round(sum(dwell[r]) / len(dwell[r]), 3)} for r in entries}
	return {"visited": sorted(entries), "by_state": by, "transitions": dict(trans.most_common()),
		"n_transitions": sum(trans.values())}


def gap_metrics(rows: list[dict], meta: dict) -> dict:
	fr = frames(running(rows))
	safe = meta["safe_gap_mm"]
	below = total = 0.0
	episodes, was_below = 0, False
	for a, b in zip(fr, fr[1:]):
		dt = b["t_s"] - a["t_s"]
		if dt > MAX_FRAME_GAP_S:
			continue
		total += dt
		is_below = a["gap_rail_mm"] < safe
		below += dt if is_below else 0.0
		episodes += int(is_below and not was_below)
		was_below = is_below
	gaps = [r["gap_rail_mm"] for r in fr]
	return {"safe_gap_mm": round(safe, 1), "min_gap_mm": round(min(gaps), 1) if gaps else None,
		"gap_mm": pct(gaps, (10, 50, 90)), "time_below_safe_s": round(below, 3),
		"share_below_safe": round(below / total, 4) if total else None, "episodes_below_safe": episodes,
		"tracked_time_s": round(total, 3)}


def catch_metrics(rows: list[dict], events: list[tuple], meta: dict) -> dict:
	"""Catch = gap < capture radius, latched until it opens past 1.5× (as EngagePolicy)."""
	fr = frames(running(rows))
	cap = meta["capture_mm"]
	planned = unplanned = 0
	latched = False
	for r in fr:
		g = r["gap_rail_mm"]
		if g > 1.5 * cap:
			latched = False
		if g < cap and not latched:
			latched = True
			planned += r["reason"] == "yield"
			unplanned += r["reason"] != "yield"
	run = running(rows)
	pol = {k: (run[-1][k] - run[0][k]) if run else 0 for k in ("approaches", "wins", "unplanned")}
	lost_near = sum(1 for _, s, k, d in events if k == "tracking_lost" and d.get("near_toy"))
	return {"capture_mm": cap, "planned_wins": planned, "unplanned_catches": unplanned,
		"policy_counted": pol, "lost_near_toy": lost_near}


def velocity_error(rows: list[dict], onset_s: float, settle_s: float = 0.35) -> dict:
	"""|encoder toy velocity − command issued onset_s earlier| (rail mm/s); steady = that
	command had been held settle_s (the gantry had time to reach it)."""
	run = running(rows)
	times = [r["t_s"] for r in run]
	changed, last = [], None
	for r in run:
		v = (r["cmd_vx"], r["cmd_vy"])
		changed.append(r["t_s"] if v != last else changed[-1])
		last = v
	err, steady = [], []
	for r in run:
		i = at_or_before(times, r["t_s"] - onset_s)
		if i < 0 or not run[i]["enable"]:
			continue
		e = math.hypot(r["toy_rail_vx"] - run[i]["cmd_vx"], r["toy_rail_vy"] - run[i]["cmd_vy"])
		err.append(e)
		if run[i]["t_s"] - changed[i] >= settle_s:
			steady.append(e)
	return {"onset_s": round(onset_s, 4), "all_mm_s": pct(err), "steady_mm_s": pct(steady)}


def lookahead_error(rows: list[dict], delay_s: float) -> dict:
	"""The policy predicts the ferret at its track (rail) + velocity × loop delay; compare with
	where the ball really was then (test tracker). 'hold' = error with no prediction."""
	fr, ff = frames(running(rows)), ferret_frames(running(rows))
	times = [r["t_s"] for r in fr]
	err, hold, lunge = [], [], []
	for r in ff:
		actual = _ball_rail_at(fr, times, r["t_s"] + delay_s)
		if actual is None:
			continue
		px, py = r["ferret_rail_x"] + r["ferret_vx"] * delay_s, r["ferret_rail_y"] + r["ferret_vy"] * delay_s
		e = math.hypot(actual[0] - px, actual[1] - py)
		err.append(e)
		hold.append(math.hypot(actual[0] - r["ferret_rail_x"], actual[1] - r["ferret_rail_y"]))
		if r.get("sph_phase") == "lunge":
			lunge.append(e)
	return {"delay_s": round(delay_s, 4), "error_mm": pct(err), "no_lookahead_mm": pct(hold), "lunge_error_mm": pct(lunge)}


def _ball_rail_at(fr: list[dict], times: list[float], t: float) -> tuple[float, float] | None:
	j = at_or_before(times, t)
	if j < 0 or j + 1 >= len(fr) or fr[j + 1]["t_s"] - fr[j]["t_s"] > MAX_FRAME_GAP_S:
		return None
	a, b = fr[j], fr[j + 1]
	u = (t - a["t_s"]) / max(b["t_s"] - a["t_s"], 1e-9)
	return (a["ball_rail_x"] + u * (b["ball_rail_x"] - a["ball_rail_x"]),
		a["ball_rail_y"] + u * (b["ball_rail_y"] - a["ball_rail_y"]))


def tracking_metrics(rows: list[dict], events: list[tuple], exclude_mm: float | None = None) -> dict:
	"""Did the chase stack see the ball as the ferret, and where it really was?"""
	run = [r for r in running(rows) if r.get("new_frame")]
	seen = [r for r in run if r.get("ball_valid")]
	both = [r for r in seen if r.get("ferret_valid")]
	off = [math.hypot(r["ferret_x"] - r["ball_x"], r["ferret_y"] - r["ball_y"]) for r in both]
	truth = [math.hypot(r["ball_x"] - r["ball_true_x"], r["ball_y"] - r["ball_true_y"])
		for r in seen if r.get("ball_true_x") is not None]
	kinds = Counter(k for _, s, k, _ in events if s == "session")
	# Why: the stack ignores a disc round the toy; a ball inside it is invisible to the chase.
	near = [r for r in seen if exclude_mm and r["gap_arena_mm"] < exclude_mm]
	share = lambda n, d: round(n / d, 4) if d else None  # noqa: E731
	return {"frames": len(run), "ball_seen_share": share(len(seen), len(run)),
		"stack_saw_ball_share": share(len(both), len(seen)), "stack_vs_ball_mm": pct(off, (50, 90, 99)),
		"ball_vs_truth_mm": pct(truth) if truth else None, "stack_exclude_mm": exclude_mm,
		"frames_in_exclude_disc": len(near), "stack_lost_in_exclude_disc": sum(not r.get("ferret_valid") for r in near),
		"losses": kinds["tracking_lost"], "reacquired": kinds["reacquired"], "nudges": kinds["nudge"]}


def compute_metrics(rows: list[dict], events: list[tuple], meta: dict) -> dict:
	run = running(rows)
	return {
		"duration_s": round(run[-1]["t_s"] - run[0]["t_s"], 3) if run else 0.0,
		"states": state_metrics(rows),
		"engagement": engagement_metrics(rows, meta),
		"response": response_metrics(rows, events),
		"accuracy": {
			"gap": gap_metrics(rows, meta),
			"catches": catch_metrics(rows, events, meta),
			"toy_velocity_error": velocity_error(rows, meta.get("motion_onset_s", 0.023)),
			"lookahead": lookahead_error(rows, meta["loop_delay_s"]),
		},
		"tracking": tracking_metrics(rows, events, meta.get("exclude_mm")),
		"emulator": fidelity_metrics(rows, meta),
	}
