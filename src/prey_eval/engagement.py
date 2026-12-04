"""Engagement: how much the toy and the "ferret" actually play, not just how fast the toy reacts.

All distances are ball ↔ toy in the policy's rail frame (gap_rail_mm), from the test's own
ball tracker and the gantry encoder.

	zones      share of tracked time at contact (< 150 mm), play (150–450), near (450–750)
	           and far (≥ 750). Fixed bands, not the policy's own gaps, so runs with
	           different policy settings compare like for like.
	bouts      stretches of ≥ MIN_BOUT_S spent in play (dropouts under MAX_GAP_S bridged)
	chases     the ball closing on the toy at ≥ CLOSING_MM_S for ≥ MIN_CHASE_S from within
	           NEAR_MM; escaped = ended without a catch, caught = gap fell under capture
	toy        share of time the toy moves (≥ MOVING_MM_S), and while the ball is near,
	           whether it moves away from the ball (flee), toward it (lure) or holds

Why its own frame-gap limit (0.5 s, not metrics.MAX_FRAME_GAP_S = 0.1): the first live runs
handled ~6 frames/s, and a 0.1 s limit threw away almost all of their tracked time.
"""

from __future__ import annotations

import math

from prey_eval.series import frames, running

MAX_GAP_S = 0.5
MIN_BOUT_S = 1.0
CLOSING_MM_S = 100.0
MIN_CHASE_S = 0.3
MOVING_MM_S = 50.0
CONTACT_MM, PLAY_MM, NEAR_MM = 150.0, 450.0, 750.0  # Why 150/450: ~ferret capture / safe gap


def engagement_metrics(rows: list[dict], meta: dict) -> dict:
	fr = [r for r in frames(running(rows)) if r.get("gap_rail_mm") is not None]
	cap, safe = meta["capture_mm"], meta["safe_gap_mm"]
	steps = _steps(fr)
	total = sum(dt for _, _, dt in steps)
	if total <= 0.0:
		return {"tracked_time_s": 0.0}
	zones = _zones(steps, cap, safe, total)
	bouts = _bouts(steps, cap, safe)
	chases = _chases(steps, cap, safe)
	return {
		"tracked_time_s": round(total, 2),
		"zones": zones,
		"bouts": {"n": len(bouts), "per_min": round(60.0 * len(bouts) / total, 2),
			"mean_s": round(sum(bouts) / len(bouts), 2) if bouts else 0.0,
			"longest_s": round(max(bouts), 2) if bouts else 0.0},
		"chases": chases,
		"toy": _toy(steps, safe, total),
	}


def _steps(fr: list[dict]) -> list[tuple[dict, dict, float]]:
	return [(a, b, b["t_s"] - a["t_s"]) for a, b in zip(fr, fr[1:]) if 0.0 < b["t_s"] - a["t_s"] <= MAX_GAP_S]


def _zone(g: float, cap: float, safe: float) -> str:
	return "contact" if g < CONTACT_MM else "play" if g < PLAY_MM else "near" if g < NEAR_MM else "far"


def _zones(steps, cap: float, safe: float, total: float) -> dict:
	t = {"contact": 0.0, "play": 0.0, "near": 0.0, "far": 0.0}
	for a, _, dt in steps:
		t[_zone(a["gap_rail_mm"], cap, safe)] += dt
	return {k: round(v / total, 4) for k, v in t.items()}


def _bouts(steps, cap: float, safe: float) -> list[float]:
	out, run = [], 0.0
	for a, b, dt in steps:
		if _zone(a["gap_rail_mm"], cap, safe) == "play":
			run += dt
		else:
			if run >= MIN_BOUT_S:
				out.append(run)
			run = 0.0
	if run >= MIN_BOUT_S:
		out.append(run)
	return out


def _closing(a: dict, b: dict, dt: float) -> float:
	"""Ball speed toward the toy, rail mm/s."""
	dx, dy = a["toy_rail_x"] - a["ball_rail_x"], a["toy_rail_y"] - a["ball_rail_y"]
	n = math.hypot(dx, dy) or 1.0
	vx, vy = (b["ball_rail_x"] - a["ball_rail_x"]) / dt, (b["ball_rail_y"] - a["ball_rail_y"]) / dt
	return (vx * dx + vy * dy) / n


def _chases(steps, cap: float, safe: float) -> dict:
	n = escaped = caught = 0
	dur, min_gap, active = 0.0, 1e9, False
	for a, b, dt in steps:
		on = _closing(a, b, dt) >= CLOSING_MM_S and a["gap_rail_mm"] < NEAR_MM
		if on:
			dur, min_gap, active = dur + dt, min(min_gap, b["gap_rail_mm"]), True
			continue
		if active and dur >= MIN_CHASE_S:
			n += 1
			caught += int(min_gap < cap)
			escaped += int(min_gap >= cap)
		dur, min_gap, active = 0.0, 1e9, False
	if active and dur >= MIN_CHASE_S:
		n, caught, escaped = n + 1, caught + int(min_gap < cap), escaped + int(min_gap >= cap)
	return {"n": n, "escaped": escaped, "caught": caught, "escape_rate": round(escaped / n, 3) if n else None}


def _toy(steps, safe: float, total: float) -> dict:
	moving = near_t = flee = lure = 0.0
	for a, _, dt in steps:
		vx, vy = a.get("toy_rail_vx") or 0.0, a.get("toy_rail_vy") or 0.0
		moving += dt if math.hypot(vx, vy) >= MOVING_MM_S else 0.0
		if a["gap_rail_mm"] >= NEAR_MM:
			continue
		near_t += dt
		dx, dy = a["toy_rail_x"] - a["ball_rail_x"], a["toy_rail_y"] - a["ball_rail_y"]
		away = (vx * dx + vy * dy) / (math.hypot(dx, dy) or 1.0)
		flee += dt if away >= MOVING_MM_S else 0.0
		lure += dt if away <= -MOVING_MM_S else 0.0
	share = lambda x: round(x / near_t, 4) if near_t else None  # noqa: E731
	return {"moving_share": round(moving / total, 4), "near_time_s": round(near_t, 2),
		"flee_share": share(flee), "toward_share": share(lure),
		"hold_share": share(near_t - flee - lure)}
