"""Prey-mode run: results/sphero_prey/<run_id>/{recording,events}.csv, summary.json.

Engagement is ball ↔ ferret in arena mm, with the same fixed bands as prey_eval.engagement
(contact < 150, play 150–450, near 450–750, far ≥ 750) so prey runs compare with the
Sphero-as-ferret runs. Contacts come from the session (prey_eval.contact): each episode
a catch (ball rolling when reached) or a touch, with push bouts, time and distance.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

from characterize.recorder import _git_commit
from prey_eval.engagement import CONTACT_MM, NEAR_MM, PLAY_MM
from prey_eval.record import write_events
from prey_eval.series import pct

MAX_GAP_S = 0.5
CHASE_MM_S, CHASE_MIN_S = 100.0, 0.3


def prey_metrics(rows: list[dict], meta: dict) -> dict:
	both = [r for r in rows if r.get("new_frame") and r.get("gap_mm") not in ("", None)]
	steps = [(a, b, b["t_s"] - a["t_s"]) for a, b in zip(both, both[1:]) if 0 < b["t_s"] - a["t_s"] <= MAX_GAP_S]
	tracked = sum(dt for *_, dt in steps)
	frames = [r for r in rows if r.get("new_frame")]
	span = (frames[-1]["t_s"] - frames[0]["t_s"]) if len(frames) > 1 else 0.0
	return {"run_s": round(span, 1), "both_tracked_s": round(tracked, 1),
		"frames_per_s": round((len(frames) - 1) / span, 1) if span else None,
		"ferret_seen_share": _share(frames, "ferret_valid"), "ball_seen_share": _share(frames, "ball_valid"),
		"held_s": round(_held_time(frames), 1), "zones": _zones(steps, tracked),
		"contacts": meta.get("contacts") or {}, "chases": _chases(steps), "live_chase": _live_chase(frames),
		"modes": _modes(both), "policy": {k: meta.get(k) for k in ("safe_gap_mm", "capture_mm", "wins", "unplanned", "approaches")}}


def _share(frames: list[dict], key: str) -> float | None:
	return round(sum(int(r[key]) for r in frames) / len(frames), 3) if frames else None


def _held_time(frames: list[dict]) -> float:
	return sum(b["t_s"] - a["t_s"] for a, b in zip(frames, frames[1:]) if a.get("held") and b["t_s"] - a["t_s"] <= MAX_GAP_S)


def _zones(steps, total: float) -> dict:
	t = Counter()
	for a, _, dt in steps:
		g = a["gap_mm"]
		t["contact" if g < CONTACT_MM else "play" if g < PLAY_MM else "near" if g < NEAR_MM else "far"] += dt
	return {k: round(t[k] / total, 3) if total else None for k in ("contact", "play", "near", "far")}


def _closing(a: dict, b: dict, dt: float) -> float:
	"""Ferret speed toward the ball (mm/s), from consecutive frames."""
	dx, dy = a["ball_x"] - a["ferret_x"], a["ball_y"] - a["ferret_y"]
	n = math.hypot(dx, dy) or 1.0
	return ((b["ferret_x"] - a["ferret_x"]) * dx + (b["ferret_y"] - a["ferret_y"]) * dy) / n / dt


def _live_chase(frames: list[dict]) -> dict:
	"""Time and bouts the live chase decision (recording 'chasing' column) was on."""
	s, bouts, prev, prev_t = 0.0, 0, 0, None
	for r in frames:
		on, t = int(r.get("chasing") or 0), r["t_s"]
		if on and prev_t is not None and prev and t - prev_t <= MAX_GAP_S:
			s += t - prev_t
		bouts += int(on and not prev)
		prev, prev_t = on, t
	return {"s": round(s, 1), "bouts": bouts}


def _chases(steps) -> dict:
	"""The ferret running at the ball (≥ CHASE_MM_S for ≥ CHASE_MIN_S from within NEAR_MM)."""
	n = caught = 0
	dur, low, on = 0.0, 1e9, False
	for a, b, dt in steps:
		if _closing(a, b, dt) >= CHASE_MM_S and a["gap_mm"] < NEAR_MM:
			dur, low, on = dur + dt, min(low, b["gap_mm"]), True
			continue
		if on and dur >= CHASE_MIN_S:
			n, caught = n + 1, caught + int(low < CONTACT_MM)
		dur, low, on = 0.0, 1e9, False
	if on and dur >= CHASE_MIN_S:
		n, caught = n + 1, caught + int(low < CONTACT_MM)
	return {"n": n, "reached_ball": caught, "kept_off": n - caught}


def _modes(rows: list[dict]) -> dict:
	c = Counter(r["mode"] for r in rows if r.get("mode"))
	n = sum(c.values())
	return {k: round(v / n, 3) for k, v in c.most_common()} if n else {}


def save_prey_run(results_dir: Path, info: dict, res, rig) -> tuple[Path, dict]:
	run_dir = results_dir / "sphero_prey" / info["run_id"]
	run_dir.mkdir(parents=True, exist_ok=True)
	cols = sorted({k for r in res.rows for k in r}, key=lambda k: (_ORDER.index(k) if k in _ORDER else 99, k))
	with (run_dir / "recording.csv").open("w", newline="") as fh:
		w = csv.DictWriter(fh, fieldnames=cols)
		w.writeheader()
		w.writerows(res.rows)
	write_events(run_dir / "events.csv", res.events)
	sends = getattr(res, "sends", [])
	if sends:
		with (run_dir / "ble_sends.csv").open("w", newline="") as fh:
			w = csv.writer(fh)
			w.writerow(["posted_s", "send_start_s", "send_done_s", "heading", "speed_units"])
			w.writerows(sends)
	m = prey_metrics(res.rows, res.meta) if res.rows else {}
	m["run"] = info
	m["calibration"] = res.calibration
	m["loop_timing"] = loop_timing(res.rows, sends)
	if res.meta.get("ball_test"):
		m["ball_test"] = res.meta["ball_test"]
	(run_dir / "summary.json").write_text(json.dumps(m, indent=2, default=str))
	return run_dir, m


def loop_timing(rows: list[dict], sends: list) -> dict:
	"""Camera drops, PC skips, how late frames reach the PC, and the Bluetooth sends: rate,
	wait for the slot, and how long each send took. Why: splits the loop delay into parts."""
	fr = [r for r in rows if r.get("new_frame") and r.get("cam_block") not in (None, "")]
	gaps = [b["cam_block"] - a["cam_block"] - 1 for a, b in zip(fr, fr[1:]) if b["cam_block"] > a["cam_block"]]
	skips = [b["cam_skipped"] for b in fr[1:] if b.get("cam_skipped") not in (None, "")]
	late = [r["grab_s"] - r["cam_ts_s"] for r in rows if r.get("new_frame") and _num(r.get("grab_s")) and _num(r.get("cam_ts_s"))]
	# Why less the smallest: the camera clock has its own zero; the quickest frame sets it.
	late_ms = [(x - min(late)) * 1e3 for x in late] if late else []
	# Why only the trial: warm-up and calibration send slowly and would dilute the rate.
	if rows:
		sends = [x for x in sends if rows[0]["t_s"] <= x[1] <= rows[-1]["t_s"]]
	span = (rows[-1]["t_s"] - rows[0]["t_s"]) if len(rows) > 1 else 0.0
	return {"frames_processed": len(fr), "frames_missing": sum(gaps) if fr else None,
		"frames_skipped_by_pc": sum(skips) if skips else None,
		"frames_lost_before_pc": (sum(gaps) - sum(skips)) if fr and skips else None,
		"frame_late_ms": pct(late_ms) if late_ms else None,
		"ble_sends": len(sends), "ble_sends_per_s": round(len(sends) / span, 1) if span > 0 else None,
		"ble_wait_ms": pct([(a - p) * 1e3 for p, a, *_ in sends]) if sends else None,
		"ble_send_ms": pct([(b - a) * 1e3 for _, a, b, *_ in sends]) if sends else None}


def _num(v) -> bool:
	return isinstance(v, (int, float))


_ORDER = ["t_s", "new_frame", "ball_valid", "ball_x", "ball_y", "ball_vx", "ball_vy", "ferret_valid", "ferret_x",
	"ferret_y", "gap_mm", "held", "mode", "cmd_vx", "cmd_vy", "sent_units", "sent_course"]


def prey_run_info(args, res, rig, profile_label: str) -> dict:
	cal = res.calibration
	rid = getattr(args, "run_id", None) or time.strftime("%Y%m%d-%H%M%S") + ("-dry" if rig.dry_run else "")
	return {"run_id": rid,
		"date": time.strftime("%Y-%m-%d %H:%M:%S"), "git": _git_commit(), "dry_run": int(rig.dry_run),
		"mode": "prey" if res.meta.get("drive", True) else "prey-still", "age_band": profile_label, "sphero_name": getattr(rig.sphero, "name", ""),
		"sphero_max_speed_mm_s": round(cal.max_speed_mm_s, 1) if cal else "", "seconds": args.prey,
		"lag_s": res.meta.get("lag_s"), "seed": args.seed, "abort": res.abort or "", "note": args.note,
		"overrides": list(getattr(args, "prey_set", []) or []), "video": res.meta.get("video"),
		"contact_pause": bool(getattr(args, "contact_pause", False)),
		"prey_style": getattr(args, "prey_style", "lure_chase"),
		"wins": getattr(args, "wins", None),
		"held_nudge": not getattr(args, "held_stop", False),
		"ball_color": getattr(args, "ball_color", "white"),
		"camera_fps_reported": rig.meta.get("camera_fps_reported")}
