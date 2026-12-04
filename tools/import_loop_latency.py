#!/usr/bin/env python3
"""Turn loop_latency_test.py runs into config/loop_latency.json.

	python3 tools/import_loop_latency.py loop_latency_marker.json loop_latency_marker2.json
	python3 tools/import_loop_latency.py run.json --out config/loop_latency.json

Each run's .trace.csv (next to its .json) gives how far the toy on the floor lags the
carriage. Several runs are pooled by taking the median of their medians. Why a separate
step: re-running the test after a toy, tape, camera or USB change should update the sim
and chase in one command, and the JSON keeps where every number came from.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

STAGES = {
	"capture": "capture_ms",
	"detect": "detect_ms",
	"decide": "decide_ms (frame received -> command sent)",
	"command_rtt": "cmd_rtt_ms",
	"motion_onset": "cmd_to_encoder_motion_ms_minus_buildup",
}
LAG_AT_MM = 2.0  # Why: past the marker's resting jitter, before the toy is up to speed.


def carriage_mm(t_ms: np.ndarray, onset_ms: float, accel: float, speed: float) -> np.ndarray:
	"""Trapezoid start from rest: where the carriage is t ms after the command."""
	t = np.clip((np.asarray(t_ms, float) - onset_ms) * 1e-3, 0.0, None)
	ta = speed / accel
	return np.where(t < ta, 0.5 * accel * t ** 2, 0.5 * accel * ta ** 2 + speed * (t - ta))


def read_trace(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
	rows: dict[int, list[tuple[float, float]]] = {}
	with open(path, newline="") as fh:
		for r in csv.DictReader(fh):
			if r["disp_mm"]:
				rows.setdefault(int(r["trial"]), []).append((float(r["t_ms_since_cmd"]), float(r["disp_mm"])))
	return {k: (np.array([a for a, _ in v]), np.array([b for _, b in v])) for k, v in rows.items()}


def _median5(x: np.ndarray) -> np.ndarray:
	# Why: drop one- and two-frame marker flickers without shifting real motion in time.
	pad = np.pad(x, 2, mode="edge")
	return np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)


def toy_follow(trace: dict, onset: float, accel: float, speed: float) -> dict:
	"""Lag of the toy behind the carriage at LAG_AT_MM, and p90 position error while moving."""
	t_c = np.interp(LAG_AT_MM, carriage_mm(np.arange(0, 1000, 0.1), onset, accel, speed), np.arange(0, 1000, 0.1))
	lags, errs = [], []
	for t, d in trace.values():
		s = _median5(d)
		hit = np.nonzero((s > LAG_AT_MM) & (t > onset))[0]
		if hit.size:
			lags.append(float(t[hit[0]]) - t_c)
		moving = t > t_c + 50.0
		errs.extend(np.abs(s[moving] - carriage_mm(t[moving], onset, accel, speed)))
	return {"lag_ms": round(float(np.median(lags)), 1) if lags else None,
		"error_p90_mm": round(float(np.percentile(errs, 90)), 1) if errs else None,
		"trials": len(lags)}


def import_run(run_json: Path) -> dict:
	rep = json.loads(run_json.read_text())
	med = {k: rep[v]["p50"] for k, v in STAGES.items()}
	g, s = rep["gantry"], rep["settings"]
	out = {"median": med, "run": run_json.name, "exposure_ms": s["exposure_us"] / 1e3,
		"frame_interval_ms": rep["camera"]["frame_interval_ms"]["p50"], "marker": rep.get("marker")}
	trace = run_json.with_suffix(".trace.csv")
	if trace.exists() and s.get("marker"):
		# Why: only marker runs track the toy itself; background-difference runs on the
		# striped floor report stripe edges, not toy motion.
		out["toy"] = toy_follow(read_trace(trace), med["motion_onset"], g["stored_accel_mm_s2"], s["speed"])
	return out


def pool(runs: list[dict]) -> dict:
	m = lambda xs: round(float(np.median([x for x in xs if x is not None])), 2)
	toys = [r["toy"] for r in runs if r.get("toy")]
	diam = [(r.get("marker") or {}).get("toy_diameter_mm") for r in runs]
	return {
		"measured": dt.date.today().isoformat(),
		"source": ", ".join(r["run"] for r in runs) + " (tools/loop_latency_test.py)",
		"axis": "Y",
		"camera": {"exposure_ms": runs[-1]["exposure_ms"], "frame_interval_ms": m([r["frame_interval_ms"] for r in runs])},
		"median_ms": {k: m([r["median"][k] for r in runs]) for k in STAGES},
		"toy": {"lag_ms": m([t["lag_ms"] for t in toys]) if toys else 0.0,
			"error_p90_mm": m([t["error_p90_mm"] for t in toys]) if toys else 0.0,
			"diameter_mm": m(diam) if any(d is not None for d in diam) else None},
	}


def main(argv=None) -> None:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("runs", nargs="+", type=Path, help="loop_latency_test.py .json outputs")
	p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "loop_latency.json")
	a = p.parse_args(argv)
	runs = [import_run(r) for r in a.runs]
	for r in runs:
		print(r["run"], r["median"], r.get("toy"))
	cfg = pool(runs)
	a.out.write_text(json.dumps(cfg, indent="\t") + "\n")
	print(f"wrote {a.out}")
	print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
	main()
