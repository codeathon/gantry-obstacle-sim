#!/usr/bin/env python3
"""Turn loop_latency_test.py runs into config/loop_latency.json.

	python3 tools/import_loop_latency.py loop_latency_marker.json loop_latency_marker2.json
	python3 tools/import_loop_latency.py run.json --out config/loop_latency.json

Each run's .trace.csv (next to its .json) gives how far the toy on the floor lags the
carriage. Several runs are pooled by taking the median of their medians. Motion onset and
toy lag are kept per axis (Y, X) and merged with what the file already holds, so an X run
adds to the Y numbers; the top-level values are the slower axis. Why a separate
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
	# Why: runs before --axis existed reported the Y motor number; those were all Y.
	axis = g["axis"] if isinstance(g.get("axis"), str) else "Y"
	out = {"median": med, "run": run_json.name, "axis": axis, "exposure_ms": s["exposure_us"] / 1e3,
		"frame_interval_ms": rep["camera"]["frame_interval_ms"]["p50"], "marker": rep.get("marker")}
	trace = run_json.with_suffix(".trace.csv")
	if trace.exists() and s.get("marker"):
		# Why: only marker runs track the toy itself; background-difference runs on the
		# striped floor report stripe edges, not toy motion.
		out["toy"] = toy_follow(read_trace(trace), med["motion_onset"], g["stored_accel_mm_s2"], s["speed"])
	return out


def _med(xs) -> float | None:
	xs = [x for x in xs if x is not None]
	return round(float(np.median(xs)), 2) if xs else None


def _axis_entry(runs: list[dict]) -> dict:
	toys = [r["toy"] for r in runs if r.get("toy")]
	diam = [(r.get("marker") or {}).get("toy_diameter_mm") for r in runs]
	return {"motion_onset_ms": _med([r["median"]["motion_onset"] for r in runs]),
		# Why: lockstep X sends to two motors and replies later than Y.
		"command_rtt_ms": _med([r["median"]["command_rtt"] for r in runs]),
		"toy_lag_ms": _med([t["lag_ms"] for t in toys]),
		"toy_error_p90_mm": _med([t["error_p90_mm"] for t in toys]),
		"toy_diameter_mm": _med(diam),
		"source": ", ".join(r["run"] for r in runs)}


def pool(runs: list[dict], previous: dict | None = None) -> dict:
	"""Camera/detect/RTT pooled over these runs; motion and toy per axis, merged with the
	axes already in the file. Top-level values are the slowest axis (what planning needs)."""
	per_axis = dict((previous or {}).get("per_axis", {}))
	for ax in sorted({r["axis"] for r in runs}):
		per_axis[ax] = _axis_entry([r for r in runs if r["axis"] == ax])
	worst = lambda k: max((v[k] for v in per_axis.values() if v.get(k) is not None), default=None)
	median = {k: _med([r["median"][k] for r in runs]) for k in STAGES if k not in ("motion_onset", "command_rtt")}
	median["motion_onset"] = worst("motion_onset_ms")
	median["command_rtt"] = worst("command_rtt_ms")
	return {
		"measured": dt.date.today().isoformat(),
		"source": "; ".join(f"{ax}: {v['source']}" for ax, v in sorted(per_axis.items())) + " (tools/loop_latency_test.py)",
		"axis": ",".join(sorted(per_axis)),
		"camera": {"exposure_ms": runs[-1]["exposure_ms"], "frame_interval_ms": _med([r["frame_interval_ms"] for r in runs])},
		"median_ms": median,
		"toy": {"lag_ms": worst("toy_lag_ms") or 0.0, "error_p90_mm": worst("toy_error_p90_mm") or 0.0,
			"diameter_mm": worst("toy_diameter_mm")},
		"per_axis": per_axis,
	}


def main(argv=None) -> None:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("runs", nargs="+", type=Path, help="loop_latency_test.py .json outputs")
	p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "loop_latency.json")
	p.add_argument("--fresh", action="store_true", help="drop axes already in the file instead of keeping them")
	a = p.parse_args(argv)
	runs = [import_run(r) for r in a.runs]
	for r in runs:
		print(r["run"], r["median"], r.get("toy"))
	prev = json.loads(a.out.read_text()) if a.out.exists() and not a.fresh else None
	cfg = pool(runs, prev)
	a.out.write_text(json.dumps(cfg, indent="\t") + "\n")
	print(f"wrote {a.out}")
	print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
	main()
