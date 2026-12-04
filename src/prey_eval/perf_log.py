"""Cumulative prey toy performance: one row per Sphero chase run in results/prey_performance.csv.

Why one flat row: runs must stay comparable over months (policy changes, new toy, other
Sphero), so the row carries its own run id, date, git commit, age band, Sphero and script.
"""

from __future__ import annotations

import csv
from pathlib import Path

STATES = ("lure", "tease", "evade", "recover", "yield", "caught", "tracks_invalid", "stale_frame")


def _get(d: dict, *path, default=None):
	for k in path:
		if not isinstance(d, dict) or k not in d:
			return default
		d = d[k]
	return d


def performance_row(m: dict, info: dict) -> dict:
	row = dict(info)
	st = m.get("states", {})
	row["states_visited"] = " ".join(st.get("visited", []))
	row["n_transitions"] = st.get("n_transitions", 0)
	for s in STATES:
		row[f"share_{s}"] = _get(st, "by_state", s, "share", default=0.0)
	row.update(_engagement_cols(m.get("engagement", {})))
	row.update(_response_cols(m.get("response", {})))
	row.update(_accuracy_cols(m.get("accuracy", {})))
	tr, emu = m.get("tracking", {}), m.get("emulator", {})
	row.update(stack_saw_ball_share=tr.get("stack_saw_ball_share"), tracking_losses=tr.get("losses"),
		stack_vs_ball_p90_mm=_get(tr, "stack_vs_ball_mm", "p90"),
		stack_lost_in_exclude_disc=tr.get("stack_lost_in_exclude_disc"),
		lunge_achieved_mm_s=_get(emu, "by_behaviour", "sprint:lunge", "achieved_mm_s"),
		lunge_vs_ferret=_get(emu, "by_behaviour", "sprint:lunge", "achieved_vs_ferret"),
		n_caps=len(emu.get("caps_runtime", [])), duration_s=m.get("duration_s"))
	return row


def _engagement_cols(e: dict) -> dict:
	return {
		"play_share": _get(e, "zones", "play"), "contact_share": _get(e, "zones", "contact"),
		"far_share": _get(e, "zones", "far"), "bouts_per_min": _get(e, "bouts", "per_min"),
		"longest_bout_s": _get(e, "bouts", "longest_s"), "chases": _get(e, "chases", "n"),
		"chase_escape_rate": _get(e, "chases", "escape_rate"), "toy_moving_share": _get(e, "toy", "moving_share"),
		"toy_flee_share": _get(e, "toy", "flee_share"), "toy_toward_share": _get(e, "toy", "toward_share"),
	}


def _response_cols(r: dict) -> dict:
	a, lu = r.get("all", {}), r.get("lunge_start", {})
	return {
		"resp_n": a.get("n"), "resp_not_seen": a.get("not_seen"), "resp_no_reaction": a.get("no_reaction"),
		"sphero_lag_p50_s": _get(a, "sphero_lag_s", "p50"),
		"seen_to_cmd_p50_s": _get(a, "seen_to_command_s", "p50"), "seen_to_cmd_p90_s": _get(a, "seen_to_command_s", "p90"),
		"cmd_to_toy_p50_s": _get(a, "command_to_toy_s", "p50"), "cmd_to_toy_p90_s": _get(a, "command_to_toy_s", "p90"),
		"seen_to_toy_p50_s": _get(a, "seen_to_toy_s", "p50"), "seen_to_toy_p90_s": _get(a, "seen_to_toy_s", "p90"),
		"lunge_seen_to_toy_p50_s": _get(lu, "seen_to_toy_s", "p50"),
	}


def _accuracy_cols(a: dict) -> dict:
	g, c = a.get("gap", {}), a.get("catches", {})
	return {
		"safe_gap_mm": g.get("safe_gap_mm"), "min_gap_mm": g.get("min_gap_mm"),
		"share_below_safe": g.get("share_below_safe"), "episodes_below_safe": g.get("episodes_below_safe"),
		"planned_wins": c.get("planned_wins"), "unplanned_catches": c.get("unplanned_catches"),
		"lost_near_toy": c.get("lost_near_toy"),
		"toy_vel_err_p50": _get(a, "toy_velocity_error", "all_mm_s", "p50"),
		"toy_vel_err_p90": _get(a, "toy_velocity_error", "all_mm_s", "p90"),
		"steady_vel_err_p50": _get(a, "toy_velocity_error", "steady_mm_s", "p50"),
		"lookahead_err_p50_mm": _get(a, "lookahead", "error_mm", "p50"),
		"lookahead_err_p90_mm": _get(a, "lookahead", "error_mm", "p90"),
		"no_lookahead_p50_mm": _get(a, "lookahead", "no_lookahead_mm", "p50"),
	}


def append_row(path: Path, row: dict) -> Path:
	"""Append; if new columns appeared since the file was started, rewrite it with the
	union header so old rows keep their values."""
	path.parent.mkdir(parents=True, exist_ok=True)
	old_rows, header = [], []
	if path.exists():
		with open(path, newline="") as f:
			rd = csv.DictReader(f)
			header, old_rows = list(rd.fieldnames or []), list(rd)
	cols = header + [k for k in row if k not in header]
	mode = "a" if cols == header and header else "w"
	with open(path, mode, newline="") as f:
		w = csv.DictWriter(f, cols, extrasaction="ignore")
		if mode == "w":
			w.writeheader()
			w.writerows(old_rows)
		w.writerow({k: _fmt(v) for k, v in row.items()})
	return path


def _fmt(v):
	if isinstance(v, float):
		return f"{v:.4g}"
	return "" if v is None else v
