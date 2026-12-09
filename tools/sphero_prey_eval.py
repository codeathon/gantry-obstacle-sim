#!/usr/bin/env python3
"""Score the Sphero-as-prey policy (chase.sphero_prey) against modelled ferrets.

The ferret chases a rolling ball in a 1 m arena: the ball's measured lag (BLE + spin-up),
top speed, acceleration and turn rate (simulation.adversary, turn_rate_deg_s), the policy
from chase.sphero_prey. One row per setting: every age band × ferret strategy × seed.

	python3 tools/sphero_prey_eval.py                       # the defaults in chase.sphero_prey
	python3 tools/sphero_prey_eval.py --sweep               # the tuning grid
	python3 tools/sphero_prey_eval.py --set tease_band_mm=250 --set win_every=2,4
	python3 tools/sphero_prey_eval.py --set style=classic   # the 8 Dec play modes

Columns
	catch/min   all catches per minute (failed escapes + planned wins)
	wins/min    planned wins (the ball slowed and let it)
	play%       time the gap was 150–450 mm
	bumps       catches with the ball moving INTO the ferret > 100 mm/s — must be 0
	fast        catches with the ball rolling > 150 mm/s (any direction) / all catches
	toward_s    s the ball rolled at the ferret > 150 mm/s inside 400 mm — must be ~0

Why the arena and ball numbers: a 1 m floor with the ball's centre kept 100 mm off the
walls; Sphero Mini at 650 mm/s and 600 mm/s² (calibrated Dec 2026), 720°/s turning
(spherov2 spin timing), 0.35 s lag and one BLE command per 0.12 s.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from chase.bounds import ArenaBounds  # noqa: E402
from chase.engage import EngagePolicy  # noqa: E402
from chase.sphero_prey import SPHERO_LAG_S, sphero_prey_config  # noqa: E402
from simulation.adversary import ChaseRun, Timing  # noqa: E402
import policy_eval as pe  # noqa: E402

ARENA = ArenaBounds(100.0, 900.0, 100.0, 900.0)  # ball centre; the floor is 0–1000 mm
PAD_MM = 100.0
SPEED, ACCEL, TURN = 650.0, 600.0, 720.0
TIMING = Timing(frame_age_s=0.011, motion_onset_s=SPHERO_LAG_S, toy_lag_s=0.0, control_period_s=0.12,
	gantry_accel_mm_s2=ACCEL, gantry_speed_mm_s=SPEED, turn_rate_deg_s=TURN)
# Why these knobs: the ball can never out-run a lunge, so the questions are how early it
# gives way (concede), how long it stays still under a ferret that has it (caught hold), and
# how far ahead it checks its own path against the ferret's (cross horizon, approach gain)
# given that it needs ~0.35 s to react and ~1 s to stop from top speed.
GRID = {
	"cross_horizon_s": (0.6, 1.2),
	"approach_gain_per_s": (1.5, 0.8),
	"caught_hold_s": (1.5, 3.0),
	"concede_mm": (60.0, -50.0),
}


def _one(job) -> dict:
	over, band, age, strat, seed, seconds = job
	fm, base = pe._models(age)
	cfg = sphero_prey_config(base, SPEED, ACCEL, **over)
	r = ChaseRun(EngagePolicy(replace(cfg, seed=seed)), fm, TIMING, strat, box=ARENA, seed=seed,
		pad_mm=PAD_MM).run(seconds)
	return {"band": band, "catches": r.unplanned_catches + r.wins, "wins": r.wins, "play_s": r.play_s,
		"bumps": r.bumps, "fast": r.fast_contacts, "toward_s": r.toward_fast_s, "seconds": seconds}


def score(over: dict, seconds: float, seeds: int, pool) -> dict:
	jobs = [(over, b, a, s, k, seconds) for b, a in pe.BANDS.items() for s in pe.STRATEGIES for k in range(seeds)]
	out = {"setting": over}
	for band in pe.BANDS:
		rs = [r for r in pool.map(_one, [j for j in jobs if j[1] == band])]
		mins = sum(r["seconds"] for r in rs) / 60.0
		out[band] = {"catch/min": sum(r["catches"] for r in rs) / mins, "wins/min": sum(r["wins"] for r in rs) / mins,
			"play%": 100.0 * sum(r["play_s"] for r in rs) / (60.0 * mins), "bumps": sum(r["bumps"] for r in rs),
			"toward_s": sum(r["toward_s"] for r in rs), "fast": sum(r["fast"] for r in rs),
			"n": sum(r["catches"] for r in rs)}
	return out


def _line(row: dict) -> str:
	cells = [f"{b}: {v['catch/min']:.1f}/min (wins {v['wins/min']:.1f}) play {v['play%']:.0f}% "
		f"fast {v['fast']}/{v['n']} bumps {v['bumps']} toward {v['toward_s']:.1f}s" for b, v in row.items() if b != "setting"]
	return f"{row['setting']}\n    " + "\n    ".join(cells)


def _parse_set(items: list[str]) -> dict:
	over = {}
	for it in items:
		k, v = it.split("=", 1)
		if k == "style":
			over[k] = v
		elif k == "win_every":
			over[k] = tuple(int(x) for x in v.split(","))
		elif "," in v:  # a range, e.g. orbit_hold_s=1,2 or provoke_dart_mm_s=600,2000
			over[k] = tuple(float(x) for x in v.split(","))
		else:
			over[k] = float(v)
	return over


def main() -> None:
	p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	p.add_argument("--seconds", type=float, default=60.0)
	p.add_argument("--seeds", type=int, default=2)
	p.add_argument("--sweep", action="store_true")
	p.add_argument("--set", action="append", default=[], help="override, e.g. tease_band_mm=250")
	p.add_argument("--workers", type=int, default=None)
	a = p.parse_args()
	settings = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())] if a.sweep else [_parse_set(a.set)]
	with Pool(a.workers) as pool:
		for over in settings:
			print(_line(score(over, a.seconds, a.seeds, pool)), flush=True)


if __name__ == "__main__":
	main()
