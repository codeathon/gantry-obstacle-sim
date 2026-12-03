"""Load config/ferret_profile.json for the chase policy and its adversary tests.

	from characterize.profile import load_profile
	kit = load_profile(age_pnd=40)          # median kit of that age, active play
	worst = load_profile(worst_case=True)   # design target (90th pct of active sessions ≥P36)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "ferret_profile.json"
BANDS = [(0, 35, "P30-35"), (36, 42, "P36-42"), (43, 49, "P43-49"), (50, 999, "P50+")]


@dataclass(frozen=True)
class FerretProfile:
	label: str
	max_speed_mm_s: float          # p99 speed: what it can sustain
	peak_speed_mm_s: float         # fastest bursts
	max_accel_mm_s2: float         # fast walk→run starts
	lunge_distance_mm: float       # distance to the toy when a burst toward it starts
	capture_radius_mm: float       # centroid distance just before contact
	speed_p95_mm_s: float | None = None  # ordinary fast movement, below bursts
	mean_accel_mm_s2: float | None = None
	engagement_bout_s: float | None = None
	engagement_rest_s: float | None = None
	n_sessions: int = 0


def load_profile(age_pnd: float | None = None, worst_case: bool = False, path: Path | None = None) -> FerretProfile:
	data = json.loads(Path(path or DEFAULT_PATH).read_text())
	if worst_case:
		w = data["worst_case_kit"]
		base = _band(data, 43)
		return FerretProfile(
			label="worst_case_kit",
			max_speed_mm_s=w["ferret_max_speed_mm_s"], peak_speed_mm_s=w["ferret_peak_speed_mm_s"],
			max_accel_mm_s2=w["ferret_max_accel_mm_s2"], lunge_distance_mm=w["ferret_lunge_distance_mm"],
			capture_radius_mm=w["capture_radius_centroid_mm"], mean_accel_mm_s2=base.get("ferret_mean_accel_mm_s2"),
			speed_p95_mm_s=w.get("ferret_speed_p95_mm_s", base.get("ferret_speed_p95_mm_s")),
			engagement_bout_s=base.get("engagement_bout_s"), engagement_rest_s=base.get("engagement_rest_s"),
			n_sessions=w["n_sessions"],
		)
	b = _band(data, 43 if age_pnd is None else age_pnd)
	return FerretProfile(
		label=b["_label"],
		max_speed_mm_s=b["ferret_max_speed_mm_s"], peak_speed_mm_s=b["ferret_peak_speed_mm_s"],
		max_accel_mm_s2=b["ferret_max_accel_mm_s2"], lunge_distance_mm=b["ferret_lunge_distance_mm"],
		capture_radius_mm=b["capture_radius_centroid_mm"], mean_accel_mm_s2=b.get("ferret_mean_accel_mm_s2"),
		speed_p95_mm_s=b.get("ferret_speed_p95_mm_s"),
		engagement_bout_s=b.get("engagement_bout_s"), engagement_rest_s=b.get("engagement_rest_s"),
		n_sessions=b["n_sessions"],
	)


def profile_from_spec(spec) -> FerretProfile:
	"""Config value → profile. "worst_case" | {"age_pnd": 40} | {"worst_case": true, "path": ...}."""
	if spec in (None, "worst_case"):
		return load_profile(worst_case=True)
	if isinstance(spec, dict):
		return load_profile(age_pnd=spec.get("age_pnd"), worst_case=bool(spec.get("worst_case")),
			path=Path(spec["path"]) if spec.get("path") else None)
	raise ValueError(f"ferret_profile must be 'worst_case' or an object, got {spec!r}")


def _band(data: dict, age: float) -> dict:
	"""Active-play band for the age; nearest active band if that one is empty.

	Why: only sessions with a toy to chase say anything about chasing; no
	active sessions exist past P49, so older ages use the oldest active band.
	"""
	bands = data["bands_active"]
	label = next(lab for lo, hi, lab in BANDS if lo <= age <= hi)
	if bands.get(label, {}).get("n_sessions"):
		return {**bands[label], "_label": f"{label} active"}
	filled = [lab for _, _, lab in BANDS if bands.get(lab, {}).get("n_sessions")]
	order = [lab for _, _, lab in BANDS]
	near = min(filled, key=lambda lab: abs(order.index(lab) - order.index(label)))
	return {**bands[near], "_label": f"{near} active (no {label} data)"}
