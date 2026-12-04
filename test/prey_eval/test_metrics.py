"""Metrics on a synthetic recording with planted latencies, and the cumulative CSV."""

from __future__ import annotations

import csv

from prey_eval.metrics import compute_metrics
from prey_eval.perf_log import append_row, performance_row

T_CMD, T_SEEN, T_REACT, T_TOY = 1.0, 1.05, 1.12, 1.15
META = {"safe_gap_mm": 424.0, "capture_mm": 155.0, "loop_delay_s": 0.05, "motion_onset_s": 0.03, "exclude_mm": 150.0}


def _row(t: float) -> dict:
	bx = 100.0 + max(0.0, t - T_SEEN) * 600.0  # ball lunges toward the toy at 600 mm/s
	toy_v = min(1000.0, max(0.0, t - T_TOY) * 4000.0)
	toy_x = 700.0 + (0.5 * 4000.0 * max(0.0, t - T_TOY) ** 2 if toy_v < 1000.0 else 0.0)
	evade = t >= T_REACT
	return {
		"t_s": t, "new_frame": 1, "trial_phase": "running", "ball_valid": 1, "ferret_valid": 1,
		"ball_x": bx, "ball_y": 300.0, "ball_rail_x": bx, "ball_rail_y": 300.0,
		"ferret_x": bx, "ferret_y": 300.0, "ferret_rail_x": bx, "ferret_rail_y": 300.0,
		"ferret_vx": 600.0 if t > T_SEEN else 0.0, "ferret_vy": 0.0,
		"toy_x": toy_x, "toy_y": 300.0, "toy_rail_x": toy_x, "toy_rail_y": 300.0,
		"toy_rail_vx": toy_v, "toy_rail_vy": 0.0,
		"reason": "evade" if evade else "tease", "enable": 1,
		"cmd_vx": 1000.0 if evade else 0.0, "cmd_vy": 0.0,
		"gap_rail_mm": toy_x - bx, "gap_arena_mm": toy_x - bx,
		"sph_mode": "sprint", "sph_phase": "lunge" if t >= T_CMD else "close",
		"sph_want_mm_s": 1623.0, "sph_cmd_mm_s": 600.0 if t >= T_CMD else 0.0,
		"approaches": 0, "wins": 0, "unplanned": 0,
	}


def _recording():
	rows = [_row(i * 0.005) for i in range(400)]  # 2 s at 200 fps
	events = [(T_CMD, "emulator", "lunge_start", {"mode": "sprint", "cmd_mm_s": 600.0})]
	return rows, events


def test_response_latencies_are_recovered() -> None:
	rows, events = _recording()
	m = compute_metrics(rows, events, META)
	r = m["response"]["lunge_start"]
	assert r["n"] == 1 and r["not_seen"] == 0 and r["no_reaction"] == 0
	assert abs(r["sphero_lag_s"]["p50"] - (T_SEEN - T_CMD)) < 0.02
	assert abs(r["seen_to_command_s"]["p50"] - (T_REACT - T_SEEN)) < 0.02
	assert abs(r["command_to_toy_s"]["p50"] - (T_TOY - T_REACT)) < 0.02
	assert abs(r["seen_to_toy_s"]["p50"] - (T_TOY - T_SEEN)) < 0.02


def test_states_gap_and_lookahead() -> None:
	rows, events = _recording()
	m = compute_metrics(rows, events, META)
	st = m["states"]
	assert st["visited"] == ["evade", "tease"] and st["transitions"] == {"tease->evade": 1}
	assert abs(st["by_state"]["tease"]["time_s"] - T_REACT) < 0.01
	gap = m["accuracy"]["gap"]
	assert gap["min_gap_mm"] < 424.0 < gap["gap_mm"]["max"] and gap["episodes_below_safe"] == 1
	# Why: constant-velocity lunge → the look-ahead is exact once the track has the velocity.
	assert m["accuracy"]["lookahead"]["error_mm"]["p50"] < 1.0
	assert m["tracking"]["stack_saw_ball_share"] == 1.0


def test_performance_csv_gets_one_row_per_run(tmp_path) -> None:
	rows, events = _recording()
	m = compute_metrics(rows, events, META)
	path = tmp_path / "prey_performance.csv"
	for i in range(3):
		append_row(path, performance_row(m, {"run_id": f"r{i}", "date": "2026-12-04", "git": "abc",
			"age_band": "worst_case_kit", "sphero_model": "Sphero Mini", "script": "sprint:2"}))
	append_row(path, dict(performance_row(m, {"run_id": "r3"}), new_column=1))
	with open(path) as f:
		got = list(csv.DictReader(f))
	assert [r["run_id"] for r in got] == ["r0", "r1", "r2", "r3"]
	assert got[0]["sphero_model"] == "Sphero Mini" and got[3]["new_column"] == "1"
	assert float(got[0]["seen_to_cmd_p50_s"]) > 0.0
