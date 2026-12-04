"""Write one run: results/sphero_chase/<run_id>/{recording,events}.csv, metrics.json, meta.json,
and append its row to results/prey_performance.csv."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

from characterize.recorder import _git_commit
from prey_eval.metrics import compute_metrics
from prey_eval.perf_log import append_row, performance_row
from prey_eval.record import RECORD_COLUMNS, write_csv, write_events


def metrics_meta(res, rig) -> dict:
	"""Everything metrics need beyond the rows (policy constants, caps, BLE acks)."""
	zb = rig.cfg.zaber
	onset_ms = zb.motion_onset_ms if zb.motion_onset_ms is not None else zb.command_rtt_ms
	return dict(res.meta, motion_onset_s=onset_ms * 1e-3, static_caps=res.static_caps,
		cap_log=res.cap_log, limits=res.limits, acks=res.acks)


def run_info(args, res, rig, profile_label: str) -> dict:
	cal = res.calibration
	return {
		"run_id": time.strftime("%Y%m%d-%H%M%S") + ("-dry" if rig.dry_run else ""),
		"date": time.strftime("%Y-%m-%d %H:%M:%S"), "git": _git_commit(), "dry_run": int(rig.dry_run),
		"age_band": profile_label, "sphero_model": getattr(rig.sphero, "model", ""),
		"sphero_name": getattr(rig.sphero, "name", ""), "script": args.script, "repeat": args.repeat,
		"seed": args.seed, "abort": res.abort or "",
		"stack_exclude_mm": rig.meta.get("stack_exclude_mm"),
		"detector": "lone_blob_is_toy" if rig.meta.get("lone_blob_is_toy", True) else "lone_blob_is_ferret",
		"check_ok": int(res.check.ok) if res.check is not None else "",
		"sphero_max_speed_mm_s": round(cal.max_speed_mm_s, 1) if cal else "",
		"policy_vs": getattr(args, "policy_vs", "ferret"),
		"safe_gap_mm": round(rig.policy.safe_gap, 1),
		"tease_band_mm": rig.policy.cfg.tease_band_mm, "lure_beyond_mm": rig.policy.cfg.lure_beyond_mm,
		"note": args.note,
	}


def save_run(results_dir: Path, info: dict, res, rig) -> tuple[Path, dict]:
	run_dir = results_dir / "sphero_chase" / info["run_id"]
	run_dir.mkdir(parents=True, exist_ok=True)
	meta = metrics_meta(res, rig)
	write_csv(run_dir / "recording.csv", RECORD_COLUMNS, res.rows)
	write_events(run_dir / "events.csv", res.events)
	metrics = compute_metrics(res.rows, res.events, meta) if res.rows else {}
	metrics["run"] = info
	(run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json))
	full_meta = dict(info, rig=rig.meta, policy=res.meta, calibration=res.calibration,
		check=res.check, caps=res.caps, static_caps=res.static_caps, cap_log=res.cap_log, limits=res.limits)
	(run_dir / "meta.json").write_text(json.dumps(full_meta, indent=2, default=_json))
	append_row(results_dir / "prey_performance.csv", performance_row(metrics, info))
	return run_dir, metrics


def _json(o):
	if dataclasses.is_dataclass(o):
		return dataclasses.asdict(o)
	return str(o)
