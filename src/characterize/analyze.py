"""Session(s) → ferret_profile.json + report.md.

	PYTHONPATH=src python -m characterize.analyze captures/characterize/*/2026* --out ferret_profile.json

Uses offline full-rate tracks (tracks.csv, made from frames.u8 on first run)
when video was recorded, else the ~30 fps live telemetry (flagged low_rate).
Pooled numbers are recomputed from the raw samples of every session.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from characterize import metrics as M
from characterize.kinematics import Kin, differentiate, resample
from characterize.retrack import _read_csv, retrack

STIMULI = {"maneuver": "maneuver", "sprint_start": "sprint", "step": "gantry_step"}


def main(argv: list[str] | None = None) -> dict:
	args = _parse(argv if argv is not None else sys.argv[1:])
	raws = []
	for s in args.sessions:
		path = Path(s)
		print(f"· {path}", file=sys.stderr)
		raws.append(session_raw(path, retrack_video=args.retrack, window_s=args.window_ms / 1000.0,
			area_mm2=(args.min_area_mm2, args.max_area_mm2)))
	profile = build_profile(raws, args.contact_mm)
	out = Path(args.out)
	out.write_text(json.dumps(_clean(profile), indent=2))
	(out.with_suffix(".md")).write_text(report_md(profile))
	print(f"profile → {out}\nreport  → {out.with_suffix('.md')}", file=sys.stderr)
	return profile


def _parse(argv):
	p = argparse.ArgumentParser(description="Analyse characterization sessions")
	p.add_argument("sessions", nargs="+")
	p.add_argument("--out", default="ferret_profile.json")
	p.add_argument("--retrack", action="store_true", help="redo tracks.csv even if present")
	p.add_argument("--window-ms", type=float, default=80.0,
		help="Savitzky–Golay window; 80 ms keeps 1 mm jitter under ~15%% of a 8 m/s² accel at 100–200 fps")
	p.add_argument("--contact-mm", type=float, default=120.0,
		help="contact definition for measuring (same as the lab batch), not a ferret capability")
	p.add_argument("--min-area-mm2", type=float, default=6000.0,
		help="smallest animal blob; ~2000 for a Sphero Bolt or a young kit")
	p.add_argument("--max-area-mm2", type=float, default=120000.0)
	return p.parse_args(argv)


def load_track(session: Path, retrack_video: bool, area_mm2=(6000.0, 120000.0)) -> tuple[dict, dict, str]:
	meta = json.loads((session / "meta.json").read_text())
	tel = _read_csv(session / "telemetry.csv")
	has_video = (session / "frames.u8").exists() and meta.get("video_frames", 0) > 0
	if has_video and (retrack_video or not (session / "tracks.csv").exists()):
		retrack(session, min_area_mm2=area_mm2[0], max_area_mm2=area_mm2[1])
	if has_video:
		tr = _read_csv(session / "tracks.csv")
		return meta, {
			"t": np.asarray(tr["t_s"], float), "x": np.asarray(tr["x_mm"], float),
			"y": np.asarray(tr["y_mm"], float), "valid": np.asarray(tr["valid"], float) > 0,
			"merged": np.asarray(tr["merged"], float) > 0,
			"toy_x": np.asarray(tr["toy_x_mm"], float), "toy_y": np.asarray(tr["toy_y_mm"], float),
			"length": np.asarray(tr["length_mm"], float), "ends": _ends(tr),
		}, "video"
	return meta, _telemetry_track(tel), "telemetry_low_rate"


def _ends(tr: dict) -> np.ndarray:
	return np.stack([np.asarray(tr[k], float) for k in ("end1_x_mm", "end1_y_mm", "end2_x_mm", "end2_y_mm")], axis=1)


def _telemetry_track(tel: dict) -> dict:
	new = np.asarray(tel["new_frame"], float) > 0
	g = lambda k: np.asarray(tel[k], float)[new]
	n = int(new.sum())
	return {
		"t": g("host_ns") * 1e-9, "x": g("ferret_x_mm"), "y": g("ferret_y_mm"),
		"valid": g("ferret_valid") > 0, "merged": np.zeros(n, bool),
		"toy_x": g("toy_x_mm"), "toy_y": g("toy_y_mm"),
		"length": np.full(n, np.nan), "ends": np.full((n, 4), np.nan),
	}


def session_raw(session: Path, retrack_video: bool = False, window_s: float = 0.08,
		area_mm2=(6000.0, 120000.0)) -> dict:
	meta, tr, source = load_track(session, retrack_video, area_mm2)
	nose = _nose_dist(tr)
	# Why two tracks: accel needs the strict no-touch filter; velocity-only
	# metrics (latency, pursuit lead) survive touching and need those frames.
	k = differentiate(tr["t"], tr["x"], tr["y"], _kin_valid(tr, nose), window_s=window_s)
	kv = differentiate(tr["t"], tr["x"], tr["y"], tr["valid"] & ~tr["merged"], window_s=window_s)
	# Why: encoder toy is smooth already; a longer window just removes interpolation steps.
	toy = differentiate(tr["t"], tr["toy_x"], tr["toy_y"], np.isfinite(tr["toy_x"]), window_s=0.06)
	dist = np.hypot(tr["toy_x"] - tr["x"], tr["toy_y"] - tr["y"])
	dist = np.where(tr["valid"], dist, np.nan)
	toward = M.toward_toy(k, tr["toy_x"], tr["toy_y"])
	events = _events(session, tr["t"])
	tel = _read_csv(session / "telemetry.csv")
	return {
		"session": str(session), "source": source, "meta": meta, "kin": k, "kin_vel": kv, "toy": toy,
		"dist": dist, "nose": nose, "toward": toward, "valid": tr["valid"], "merged": tr["merged"],
		"stretch_ok": _stretch_ok(tr["t"], tr["length"], tr["valid"]),
		"events": events, "segment": _segments_at(tel, tr["t"]),
		"bursts": M.bursts(k, dist, heading_ok=toward),
		"latency": {name: M.reaction_latency(kv, toy, ts, dist) for name, ts in events.items() if name in ("maneuver", "sprint")},
		"gantry": _gantry(tel),
		"operator_catches": len(events.get("operator_catch", [])),
	}


def _kin_valid(tr: dict, nose, touch_mm: float = 60.0, pad: int = 3) -> np.ndarray:
	"""Frames safe to differentiate.

	Why: when the body touches or overlaps the toy the blob is cut or fused
	and its centroid jumps tens of mm in a frame — huge fake accelerations.
	Drop touching frames and a few frames either side of any dropout.
	"""
	dist = np.hypot(tr["toy_x"] - tr["x"], tr["toy_y"] - tr["y"])
	touch = np.where(np.isfinite(nose), nose < touch_mm, dist < 150.0)
	ok = tr["valid"] & ~tr["merged"] & ~touch
	bad = ~ok
	for s in range(1, pad + 1):
		bad = bad | np.r_[bad[s:], [True] * s] | np.r_[[True] * s, bad[:-s]]
	return ~bad


def _nose_dist(tr: dict) -> np.ndarray:
	e = tr["ends"]
	d1 = np.hypot(e[:, 0] - tr["toy_x"], e[:, 1] - tr["toy_y"])
	d2 = np.hypot(e[:, 2] - tr["toy_x"], e[:, 3] - tr["toy_y"])
	# Why: the body end nearer the toy is the one that reaches it (nose or paws).
	return np.fmin(d1, d2)


def _stretch_ok(t, length, valid, max_rate: float = 400.0) -> np.ndarray:
	if not np.isfinite(length).any():
		return np.ones(len(t), bool)
	lk = differentiate(t, length, np.zeros(len(t)), valid & np.isfinite(length), window_s=0.06)
	# Why: a fast stretch/curl moves the centroid without the animal moving.
	return ~(np.abs(lk.vx) > max_rate)


def _events(session: Path, t_track) -> dict:
	ev = _read_csv(session / "events.csv")
	out: dict[str, list[float]] = {}
	for ns, src, name in zip(ev["host_ns"], ev["source"], ev["event"]):
		key = STIMULI.get(name) if src == "protocol" else f"operator_{name}"
		if key:
			out.setdefault(key, []).append(float(ns) * 1e-9)
	return out


def _segments_at(tel: dict, t) -> np.ndarray:
	tt = np.asarray(tel["host_ns"], float) * 1e-9
	seg = np.asarray([str(s) for s in tel["segment"]])
	i = np.clip(np.searchsorted(tt, t), 0, len(tt) - 1)
	return seg[i]


def _gantry(tel: dict) -> dict:
	t = np.asarray(tel["host_ns"], float) * 1e-9
	run = np.asarray([str(p) == "running" for p in tel["trial_phase"]])
	out = {}
	for ax in ("x", "y"):
		c = np.where(run, np.asarray(tel[f"cmd_v{ax}"], float), np.nan)
		e = np.where(run, np.asarray(tel[f"toy_rail_v{ax}"], float), np.nan)
		if np.nanmax(np.abs(c), initial=0.0) > 50.0:
			out[ax] = M.gantry_response(t, c, e)
	return out


def summarize(raws: list[dict], contact_mm: float) -> dict:
	k = _concat_kin([r["kin"] for r in raws])
	ok = np.concatenate([r["stretch_ok"] for r in raws])
	bursts = [b for r in raws for b in r["bursts"]]
	toward_bursts = [b for b in bursts if b["toward_toy"] and b["dist_at_onset_mm"] < 1500]
	return {
		"locomotion": M.locomotion(k),
		"locomotion_no_stretch": M.locomotion(k, stretch_ok=ok),
		"bursts": {
			"count": len(bursts),
			"peak_accel_mm_s2": M.pct([b["peak_accel_mm_s2"] for b in bursts]),
			"peak_speed_mm_s": M.pct([b["peak_speed_mm_s"] for b in bursts]),
			"t_to_1000_s": M.pct([b["t_to_1000_s"] for b in bursts], (10, 50, 90)),
			"lunge_onset_dist_mm": M.pct([b["dist_at_onset_mm"] for b in toward_bursts], (10, 50, 90)),
		},
		"reaction_latency_s": _pooled_latency(raws),
		"pursuit": _pooled_lead(raws),
		"contacts": _pooled_contacts(raws, contact_mm),
		"engagement": _pooled_engagement(raws),
		"engagement_by_segment": _by_segment(raws),
		"gantry": [r["gantry"] for r in raws if r["gantry"]],
		"operator_catches": sum(r["operator_catches"] for r in raws),
	}


def _pooled_latency(raws) -> dict:
	"""Per-event knees pooled; event-average knee weighted by events per session."""
	out = {}
	for name in sorted({n for r in raws for n in r["latency"]}):
		parts = [r["latency"][name] for r in raws if r["latency"].get(name, {}).get("n")]
		vals = [v for p in parts for v in p["values"]]
		pooled = [(p["pooled_s"], p["n"]) for p in parts if math.isfinite(p.get("pooled_s", math.nan))]
		n = sum(w for _, w in pooled)
		out[name] = {**M.pct(vals, (10, 25, 50, 75, 90)), "values": vals,
			"event_average_s": sum(v * w for v, w in pooled) / n if n else math.nan}
	return out


def _concat_kin(ks: list[Kin]) -> Kin:
	cat = lambda name: np.concatenate([getattr(k, name) for k in ks])
	return Kin(cat("t"), cat("x"), cat("y"), cat("vx"), cat("vy"), cat("ax"), cat("ay"), ks[0].dt)


def _pooled_lead(raws) -> dict:
	parts = [M.pursuit_lead(r["kin_vel"], r["toy"]) for r in raws]
	parts = [p for p in parts if "curve" in p]
	if not parts:
		return {"n": 0}
	n = sum(p["n"] for p in parts)
	taus = list(parts[0]["curve"])
	curve = {tau: sum(p["curve"][tau] * p["n"] for p in parts) / n for tau in taus}
	best = min(curve, key=curve.get)
	return {"lead_s": float(best), "angle_err_deg_at_lead": curve[best],
		"angle_err_deg_pure_pursuit": curve[taus[0]], "n": n, "curve": curve}


def _pooled_contacts(raws, contact_mm: float) -> dict:
	cat = lambda key: np.concatenate([r[key] for r in raws])
	# Why: offset each session's clock so contact look-backs never span files.
	t = np.concatenate([r["kin"].t - r["kin"].t[0] + 1e5 * i for i, r in enumerate(raws)])
	out = M.contacts(t, cat("valid"), cat("merged"), cat("dist"), cat("nose"), contact_mm)
	minutes = sum((r["kin"].t[-1] - r["kin"].t[0]) for r in raws) / 60.0
	out["per_min"] = out["count"] / minutes if minutes > 0 else 0.0
	return out


def _pooled_engagement(raws) -> dict:
	t = np.concatenate([r["kin"].t - r["kin"].t[0] + 1e5 * i for i, r in enumerate(raws)])
	cat = lambda key: np.concatenate([r[key] for r in raws])
	return M.engagement(t, np.concatenate([r["kin"].speed for r in raws]), cat("dist"), cat("toward"))


def _by_segment(raws) -> dict:
	"""Engaged fraction per protocol segment (e.g. laps_v600). Why: interest vs toy speed."""
	out = {}
	for seg in sorted({str(x) for r in raws for x in set(r["segment"])} - {"", "nan"}):
		parts = [(r, r["segment"] == seg) for r in raws]
		parts = [(r, m) for r, m in parts if m.any()]
		t = np.concatenate([r["kin"].t[m] - r["kin"].t[0] + 1e5 * i for i, (r, m) in enumerate(parts)])
		cat = lambda key: np.concatenate([r[key][m] for r, m in parts])
		e = M.engagement(t, np.concatenate([r["kin"].speed[m] for r, m in parts]), cat("dist"), cat("toward"))
		out[seg] = {"engaged_frac": e["engaged_frac"], "frames": int(len(t)), "bout_s_p50": e["bout_s"].get("p50")}
	return out


def build_profile(raws: list[dict], contact_mm: float = 120.0) -> dict:
	s = summarize(raws, contact_mm)
	return {
		"for_software": for_software(s),
		"summary": s,
		"sessions": [{"path": r["session"], "source": r["source"], "protocols": r["meta"].get("protocols"),
			"minutes": float((r["kin"].t[-1] - r["kin"].t[0]) / 60.0), "note": r["meta"].get("note", ""),
			"ground_truth": r["meta"].get("synthetic_ferret")} for r in raws],
	}


def for_software(s: dict) -> dict:
	"""The handful of numbers the chase policy / adversary harness consume."""
	loc = s["locomotion_no_stretch"]
	lat = s["reaction_latency_s"].get("maneuver", {})
	g = lambda d, k: d.get(k, math.nan) if isinstance(d, dict) else math.nan
	return {
		"ferret_max_speed_mm_s": g(loc["speed_mm_s"], "p99"),
		"ferret_max_accel_mm_s2": g(loc["accel_mm_s2"], "p99"),
		"ferret_max_decel_mm_s2": g(loc["decel_mm_s2"], "p99"),
		"ferret_max_lateral_accel_mm_s2": g(loc["lateral_accel_mm_s2"], "p99"),
		"ferret_reaction_latency_s": g(lat, "event_average_s"),
		"ferret_reaction_latency_fast_s": g(lat, "p10"),
		"ferret_pursuit_lead_s": s["pursuit"].get("lead_s", math.nan),
		"ferret_lunge_distance_mm": g(s["bursts"]["lunge_onset_dist_mm"], "p50"),
		# Why: first-derivative cross-check on accel — 1 m/s divided by time to reach it.
		"ferret_mean_accel_0_to_1000_mm_s2": 1000.0 / g(s["bursts"]["t_to_1000_s"], "p10") if g(s["bursts"]["t_to_1000_s"], "p10") > 0 else math.nan,
		"capture_radius_centroid_mm": g(s["contacts"]["centroid_dist_before_mm"], "p90"),
		"capture_radius_nose_mm": g(s["contacts"]["nose_dist_before_mm"], "p90"),
		"engagement_bout_s": g(s["engagement"]["bout_s"], "p50"),
		"engagement_rest_s": g(s["engagement"]["rest_s"], "p50"),
	}


def report_md(profile: dict) -> str:
	fs = profile["for_software"]
	lines = ["# Ferret profile", "", "| quantity | value |", "|---|---|"]
	for k, v in fs.items():
		lines.append(f"| {k} | {_fmt(v)} |")
	lines += ["", "## Sessions", ""]
	for s in profile["sessions"]:
		lines.append(f"- `{s['path']}` — {s['source']}, {s['minutes']:.1f} min, {s['protocols']} {s['note']}")
		if s.get("ground_truth"):
			lines.append(f"  - synthetic ground truth: {s['ground_truth']}")
	sm = profile["summary"]
	lines += ["", "## Engagement by segment", ""]
	for seg, v in sm["engagement_by_segment"].items():
		lines.append(f"- {seg}: {v['engaged_frac'] * 100:.0f}% engaged over {v['frames']} frames")
	lines += ["", "## Toy (gantry) response", ""]
	for g in sm["gantry"]:
		for ax, v in g.items():
			lines.append(f"- {ax}: lag {_fmt(v.get('lag_s'))} s, accel p99 {_fmt(v.get('accel_mm_s2', {}).get('p99'))} mm/s², max {_fmt(v.get('max_speed_mm_s'))} mm/s")
	lines += ["", "Full distributions are in the JSON `summary`.", ""]
	return "\n".join(lines)


def _clean(v):
	# Why: strict JSON — NaN becomes null so other tools can load the profile.
	if isinstance(v, dict):
		return {str(k): _clean(x) for k, x in v.items()}
	if isinstance(v, (list, tuple)):
		return [_clean(x) for x in v]
	if isinstance(v, (float, np.floating)):
		return float(v) if math.isfinite(v) else None
	if isinstance(v, np.integer):
		return int(v)
	if isinstance(v, np.bool_):
		return bool(v)
	return v


def _fmt(v) -> str:
	if v is None or (isinstance(v, float) and not math.isfinite(v)):
		return "—"
	return f"{v:.3g}" if isinstance(v, float) else str(v)


if __name__ == "__main__":
	main()
