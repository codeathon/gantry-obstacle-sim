#!/usr/bin/env python3
"""all_sessions.csv (from ferret_lab_batch.py) → config/ferret_profile.json.

Why a separate step: the batch output is per session and descriptive; the chase
software needs a few numbers per age band, plus a worst case to design against.

	python3 tools/build_ferret_profile.py config/lab_all_sessions.csv --out config/ferret_profile.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date
from pathlib import Path

import numpy as np

BANDS = [(0, 35, "P30-35"), (36, 42, "P36-42"), (43, 49, "P43-49"), (50, 999, "P50+")]
# Why: chase numbers only mean something when there was a toy to chase.
ACTIVE_TOY_FRAC = 0.4


def load(path: Path) -> list[dict]:
	rows = list(csv.DictReader(open(path)))
	for r in rows:
		for k, v in list(r.items()):
			r[k] = _num(v)
	return rows


def usable(r: dict) -> str:
	"""'' if usable, else the reason. Same rules as ferret_lab_batch summarize."""
	if r.get("error"):
		return "error"
	if not (r["valid_frac"] > 0.8):
		return "valid_frac<=0.8"
	if not (r["duration_s"] > 60):
		return "short"
	if len(json.loads(r["cams_used"])) < 2:
		return "single camera"
	if not (r["ecc"] >= 0.6):
		return "floor calibration mismatch"
	if r["post_natal_day"] is None:
		return "no age in sheet"
	return ""


def band_profile(rs: list[dict]) -> dict:
	if not rs:
		return {"n_sessions": 0}
	col = lambda k: [r[k] for r in rs if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
	rise = [r for r in rs if (r.get("rise_accel_150_500_mm_s2.n") or 0) >= 10]
	med = lambda xs: round(float(np.median(xs)), 1) if xs else None
	return {
		"n_sessions": len(rs),
		"animals": sorted({str(int(r["animal_id"])) for r in rs}),
		"headpiece_sessions": sum(1 for r in rs if r["headpiece"] in (True, "True")),
		"ferret_max_speed_mm_s": med(col("speed_mm_s.p99")),
		"ferret_peak_speed_mm_s": med(col("speed_mm_s.max")),
		"ferret_speed_p95_mm_s": med(col("speed_mm_s.p95")),
		"ferret_mean_accel_mm_s2": med([r["rise_accel_150_500_mm_s2.p50"] for r in rise]),
		"ferret_max_accel_mm_s2": med([r["rise_accel_150_500_mm_s2.p90"] for r in rise]),
		"accel_sessions": len(rise),
		"ferret_lunge_distance_mm": med(col("lunge_onset_dist_mm.p50")),
		"capture_radius_centroid_mm": med(col("contacts.dist_150ms_before_mm.p50")),
		"running_frac": _r4(col("time_budget.running_ge500")),
		"still_frac": _r4(col("time_budget.still_lt30")),
		"engaged_frac": _r4(col("engagement.engaged_frac")),
		"engagement_bout_s": med(col("engagement.bout_s.p50")),
		"engagement_rest_s": med(col("engagement.rest_s.p50")),
	}


def worst_case(rs: list[dict]) -> dict:
	"""90th percentile across active-play sessions. Why: design target, not average."""
	col = lambda k: [r[k] for r in rs if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
	p90 = lambda xs: round(float(np.percentile(xs, 90)), 1) if xs else None
	rise = [r["rise_accel_150_500_mm_s2.p90"] for r in rs if (r.get("rise_accel_150_500_mm_s2.n") or 0) >= 10]
	return {
		"n_sessions": len(rs),
		"ferret_max_speed_mm_s": p90(col("speed_mm_s.p99")),
		"ferret_peak_speed_mm_s": p90(col("speed_mm_s.max")),
		"ferret_speed_p95_mm_s": p90(col("speed_mm_s.p95")),
		"ferret_max_accel_mm_s2": p90(rise),
		# Why p90 of session medians: a session's own p90 is an approach run from across
		# the arena, not a lunge or a catch.
		"ferret_lunge_distance_mm": p90(col("lunge_onset_dist_mm.p50")),
		"capture_radius_centroid_mm": p90(col("contacts.dist_150ms_before_mm.p50")),
		"_accel_note": "10500 mm/s² = 150→500 mm/s in 3 frames: the 90 fps resolution limit, so read it as ≥8–10 m/s²",
	}


def build(rows: list[dict], source: str) -> dict:
	ok = [r for r in rows if not usable(r)]
	active = [r for r in ok if (r.get("toy_valid_frac") or 0) >= ACTIVE_TOY_FRAC]
	in_band = lambda rs, lo, hi: [r for r in rs if lo <= r["post_natal_day"] <= hi]
	return {
		"_about": "Ferret kit locomotion/chase numbers from lab mocap recordings (2 overhead cameras, 90 fps, 1 m arena). "
			"Bands are medians across sessions; 'active' = toy tracked in ≥40% of frames. mm and s.",
		"_source": source, "_generated": date.today().isoformat(),
		"_not_measured": ["ferret_reaction_latency_s", "ferret_pursuit_lead_s", "ferret_max_lateral_accel_mm_s2",
			"anything for adults (data stops at P51)"],
		"_caveats": [
			"1 m arena caps straight-line runs; adult top speed in a larger arena will be higher",
			"accel from walk→run rise time (150→500 mm/s); position-noise floor makes 2nd-derivative percentiles unusable",
			"Oct-2025/2026 sessions had little toy play; July-2025 sessions are the active-play reference",
		],
		"usable_sessions": len(ok), "active_sessions": len(active),
		"bands_active": {lab: band_profile(in_band(active, lo, hi)) for lo, hi, lab in BANDS},
		"bands_all": {lab: band_profile(in_band(ok, lo, hi)) for lo, hi, lab in BANDS},
		"worst_case_kit": worst_case([r for r in active if r["post_natal_day"] >= 36]),
		"excluded": {r["record_name"]: usable(r) for r in rows if usable(r)},
	}


def _r4(xs):
	return round(float(np.median(xs)), 4) if xs else None


def _num(v):
	if v in ("", "None", None):
		return None
	if v in ("True", "False"):
		return v == "True"
	try:
		return float(v)
	except ValueError:
		return v


def main(argv=None) -> None:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("csv")
	p.add_argument("--out", default="config/ferret_profile.json")
	a = p.parse_args(argv)
	prof = build(load(Path(a.csv)), Path(a.csv).name)
	Path(a.out).write_text(json.dumps(prof, indent=2))
	print(f"{prof['usable_sessions']} usable, {prof['active_sessions']} active-play sessions → {a.out}")


if __name__ == "__main__":
	main()
