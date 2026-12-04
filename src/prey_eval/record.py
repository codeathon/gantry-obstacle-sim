"""One recording row per camera frame, chase decision or Sphero command.

Two tracks of the same ball: ferret_* is what the chase stack's AnimalDetector reported as
the ferret (what the policy acted on); ball_* is the test's own tracker (where the ball
really was). Arena mm is the camera frame (y down); rail mm is the chase frame the policy
acts in (zaber.arena_map). Gaps are scored in rail mm, the frame the safe gap is defined in.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from zaber.arena_map import arena_to_gantry, travel_box

RECORD_COLUMNS = [
	"t_s", "new_frame", "frame_index", "trial_phase",
	"sph_mode", "sph_phase", "sph_course_deg", "sph_heading", "sph_units", "sph_cmd_mm_s", "sph_want_mm_s",
	"sph_sent", "ball_valid", "ball_x", "ball_y", "ball_rail_x", "ball_rail_y", "ball_true_x", "ball_true_y",
	"ferret_valid", "ferret_x", "ferret_y", "ferret_vx", "ferret_vy", "ferret_rail_x", "ferret_rail_y",
	"toy_x", "toy_y", "toy_rail_x", "toy_rail_y", "toy_rail_vx", "toy_rail_vy",
	"reason", "enable", "cmd_vx", "cmd_vy", "threat", "gap_rail_mm", "gap_arena_mm", "ferret_gap_rail_mm",
	"approaches", "wins", "unplanned", "stack_ms", "track_ms",
]
EVENT_COLUMNS = ["t_s", "source", "event", "detail"]


def _peek(gantry, name: str, fallback: str):
	# Why: ZaberGantry.peek_* reads the encoder cache; get_* would poll the serial again.
	fn = getattr(gantry, name, None) or getattr(gantry, fallback)
	return fn()


def snapshot(rig, t_rel: float, new_frame: bool, intent, sent, ball) -> dict:
	exp = rig.exp
	g = exp._gantry
	fov_w, fov_h = exp.fov_mm
	box = travel_box(g, fov_w, fov_h)
	gx, gy = _peek(g, "peek_xy", "get_xy")
	gvx, gvy = _peek(g, "peek_velocity", "get_velocity")
	tx, ty = exp.prey_arena_xy()
	d = exp.chase.last_decision
	pol = rig.policy
	row = {
		"t_s": t_rel, "new_frame": int(new_frame), "trial_phase": exp.trial.phase.value,
		"toy_x": tx, "toy_y": ty, "toy_rail_x": gx, "toy_rail_y": gy, "toy_rail_vx": gvx, "toy_rail_vy": gvy,
		"reason": d.reason, "enable": int(d.enable_motion),
		"cmd_vx": d.target_vx_mm_s if d.enable_motion else 0.0,
		"cmd_vy": d.target_vy_mm_s if d.enable_motion else 0.0, "threat": d.threat,
		"approaches": pol.approaches, "wins": pol.wins, "unplanned": pol.unplanned_catches,
	}
	row.update(_ferret_fields(exp.last_scene, box, fov_w, fov_h, gx, gy))
	row.update(_ball_fields(ball, box, fov_w, fov_h, gx, gy, tx, ty))
	row.update(_intent_fields(intent, sent))
	if rig.sim_sphero is not None:
		row["ball_true_x"], row["ball_true_y"] = rig.sim_sphero.x, rig.sim_sphero.y
	return row


def _ferret_fields(scene, box, fov_w, fov_h, gx, gy) -> dict:
	if scene is None or not scene.ferret.valid:
		return {"frame_index": scene.frame_index if scene else 0, "ferret_valid": 0}
	f = scene.ferret
	a = math.radians(f.direction_deg)
	rx, ry = arena_to_gantry(f.x_mm, f.y_mm, box, fov_w, fov_h)
	return {
		"frame_index": scene.frame_index, "ferret_valid": 1, "ferret_x": f.x_mm, "ferret_y": f.y_mm,
		# Why: TrackState direction is atan2(−dy, dx); arena y points down.
		"ferret_vx": math.cos(a) * f.speed_mm_s, "ferret_vy": -math.sin(a) * f.speed_mm_s,
		"ferret_rail_x": rx, "ferret_rail_y": ry, "ferret_gap_rail_mm": math.hypot(gx - rx, gy - ry),
	}


def _ball_fields(ball, box, fov_w, fov_h, gx, gy, tx, ty) -> dict:
	if ball is None:
		return {"ball_valid": 0}
	rx, ry = arena_to_gantry(ball[0], ball[1], box, fov_w, fov_h)
	return {"ball_valid": 1, "ball_x": ball[0], "ball_y": ball[1], "ball_rail_x": rx, "ball_rail_y": ry,
		"gap_rail_mm": math.hypot(gx - rx, gy - ry), "gap_arena_mm": math.hypot(tx - ball[0], ty - ball[1])}


def _intent_fields(intent, sent) -> dict:
	if intent is None:
		return {}
	out = {"sph_mode": intent.mode, "sph_phase": intent.phase, "sph_course_deg": intent.course_deg,
		"sph_cmd_mm_s": intent.speed_mm_s, "sph_want_mm_s": intent.want_mm_s, "sph_sent": int(sent is not None)}
	if sent is not None:
		out.update(sph_heading=sent.heading, sph_units=sent.units)
	return out


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
	with open(path, "w", newline="") as f:
		w = csv.DictWriter(f, columns, extrasaction="ignore")
		w.writeheader()
		for r in rows:
			w.writerow({k: _fmt(v) for k, v in r.items()})


def write_events(path: Path, events: list[tuple]) -> None:
	rows = [{"t_s": t, "source": s, "event": e, "detail": json.dumps(d, default=str)} for t, s, e, d in events]
	write_csv(path, EVENT_COLUMNS, rows)


def read_csv(path: Path) -> list[dict]:
	"""Back to numbers where they parse. Why: metrics run on a saved recording too."""
	with open(path, newline="") as f:
		return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _fmt(v):
	return f"{v:.4f}" if isinstance(v, float) else v


def _num(v: str):
	if v == "":
		return None
	try:
		return float(v)
	except ValueError:
		return v
