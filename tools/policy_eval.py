#!/usr/bin/env python3
"""Score the engagement chase policy against modelled ferrets: engagement and safety.

Runs every age band × ferret strategy × seed for --seconds each, with the rig's measured
delays and the gantry's limits (simulation.adversary), and prints one row per band and
strategy plus a total. Use it before and after any policy change.

	python3 tools/policy_eval.py                 # full grid, 60 s runs, 3 seeds
	python3 tools/policy_eval.py --seconds 30 --seeds 1 --csv out.csv

Columns
	catch/min   unplanned catches per minute (the toy failed to escape)
	wins        planned wins (the toy slowed and let it)
	bumps       catches with the toy moving INTO the ferret > 100 mm/s — must be 0
	fastC       catches with the toy moving > 150 mm/s at all (fleeing included)
	toward_s    s the toy moved at the ferret > 150 mm/s inside 400 mm — must be ~0
	pass_s      s the toy crossed/passed > 300 mm/s inside 200 mm of the ferret (not fleeing) — ~0
	turn_s      s the toy turned > 180°/s above 600 mm/s ("fast circles")
	play%       time the gap was 150–450 mm (engagement)
	lunges/min  ferret lunges (it stays interested)
	vmax        fastest the toy moved, mm/s
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chase.engage import EngageConfig, EngagePolicy  # noqa: E402
from simulation.adversary import ChaseRun, FerretModel, Timing  # noqa: E402
from characterize.profile import load_profile  # noqa: E402

BANDS = {"P30-35": 32, "P43": 43, "P30-51 worst": None}
STRATEGIES = ("pursuit", "intercept", "herd", "zigzag", "kit")
# Measured (config/loop_latency.json, slower axis) and gantry limits.
TIMING = Timing(frame_age_s=0.0108, motion_onset_s=0.0231, toy_lag_s=0.0145, control_period_s=0.02,
	gantry_accel_mm_s2=4291.5, gantry_speed_mm_s=1400.0)


def _models(age):
	fp = load_profile(age_pnd=age) if age else load_profile(worst_case=True)
	fm = FerretModel(fp.max_speed_mm_s, fp.peak_speed_mm_s, fp.max_accel_mm_s2, fp.lunge_distance_mm,
		fp.capture_radius_mm, bout_s=fp.engagement_bout_s, rest_s=fp.engagement_rest_s)
	cfg = EngageConfig(capture_mm=fp.capture_radius_mm, lunge_mm=fp.lunge_distance_mm,
		ferret_accel_mm_s2=fp.max_accel_mm_s2, ferret_peak_mm_s=fp.peak_speed_mm_s,
		ferret_cruise_mm_s=fp.max_speed_mm_s, loop_delay_s=0.058, toy_error_mm=11.3,
		gantry_accel_mm_s2=TIMING.gantry_accel_mm_s2, gantry_speed_mm_s=TIMING.gantry_speed_mm_s)
	return fm, cfg


def evaluate(seconds: float, seeds: int) -> list[dict]:
	rows = []
	for band, age in BANDS.items():
		fm, cfg = _models(age)
		for strat in STRATEGIES:
			agg = {"band": band, "strategy": strat, "catch/min": 0.0, "wins": 0, "bumps": 0, "fastC": 0, "toward_s": 0.0,
				"pass_s": 0.0, "turn_s": 0.0, "play%": 0.0, "lunges/min": 0.0, "vmax": 0.0}
			for seed in range(seeds):
				r = ChaseRun(EngagePolicy(replace(cfg, seed=seed)), fm, TIMING, strat, seed=seed).run(seconds)
				agg["catch/min"] += r.catches_per_min / seeds
				agg["wins"] += r.wins
				agg["bumps"] += r.bumps
				agg["fastC"] += r.fast_contacts
				agg["toward_s"] += r.toward_fast_s
				agg["pass_s"] += r.pass_fast_s
				agg["turn_s"] += r.fast_turn_s
				agg["play%"] += 100.0 * r.play_s / seconds / seeds
				agg["lunges/min"] += 60.0 * r.lunges / seconds / seeds
				agg["vmax"] = max(agg["vmax"], r.max_toy_speed)
			rows.append(agg)
	return rows


def _print(rows: list[dict]) -> None:
	cols = list(rows[0])
	print("  ".join(f"{c:>12}" for c in cols))
	for r in rows:
		print("  ".join(f"{(f'{v:.2f}' if isinstance(v, float) else str(v)):>12}" for v in r.values()))
	tot = {c: sum(r[c] for r in rows) for c in ("wins", "bumps", "fastC", "toward_s", "pass_s", "turn_s")}
	print("total:", ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in tot.items()),
		f"| mean play% {sum(r['play%'] for r in rows) / len(rows):.1f}",
		f"| mean catch/min {sum(r['catch/min'] for r in rows) / len(rows):.2f}")


def main() -> None:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--seconds", type=float, default=60.0)
	p.add_argument("--seeds", type=int, default=3)
	p.add_argument("--csv", type=Path, default=None)
	a = p.parse_args()
	rows = evaluate(a.seconds, a.seeds)
	_print(rows)
	if a.csv:
		with a.csv.open("w", newline="") as fh:
			w = csv.DictWriter(fh, fieldnames=list(rows[0]))
			w.writeheader()
			w.writerows(rows)


if __name__ == "__main__":
	main()
