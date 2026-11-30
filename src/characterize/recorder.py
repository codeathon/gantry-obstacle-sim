"""Session folder writer. Why: one layout that analyze.py can read back blind.

captures/characterize/<protocol>/<YYYYmmdd-HHMMSS>/
	meta.json       rig, protocol params, seed, git commit, frame shape
	telemetry.csv   one row per main-loop pass: tracks, toy encoder, command
	events.csv      protocol stimuli, operator keys, segment changes
	frames.u8       raw Mono8 frames (optional, see video.py)
	frames.csv      per recorded frame: camera/host timestamps
"""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

TELEMETRY_COLUMNS = [
	"host_ns", "new_frame", "frame_index", "camera_ts_ns", "trial_phase",
	"ferret_valid", "ferret_x_mm", "ferret_y_mm", "ferret_x_px", "ferret_y_px",
	"ferret_conf", "toy_x_mm", "toy_y_mm", "toy_x_px", "toy_y_px",
	"toy_rail_x_mm", "toy_rail_y_mm", "toy_rail_vx", "toy_rail_vy",
	"cmd_vx", "cmd_vy", "reason", "segment",
]
EVENT_COLUMNS = ["host_ns", "source", "event", "detail"]


class SessionRecorder:
	def __init__(self, base_dir: str | Path, protocol: str, meta: dict) -> None:
		stamp = time.strftime("%Y%m%d-%H%M%S")
		self.dir = Path(base_dir) / protocol / stamp
		self.dir.mkdir(parents=True, exist_ok=False)
		self.meta = dict(meta, protocol=protocol, started=stamp, git=_git_commit())
		self._tel_f = open(self.dir / "telemetry.csv", "w", newline="")
		self._ev_f = open(self.dir / "events.csv", "w", newline="")
		self._tel = csv.writer(self._tel_f)
		self._ev = csv.writer(self._ev_f)
		self._tel.writerow(TELEMETRY_COLUMNS)
		self._ev.writerow(EVENT_COLUMNS)
		self.rows = 0
		self._last_flush = time.monotonic()
		self.write_meta()

	def write_meta(self) -> None:
		# Why: rewritten at close so frame counts/drops land next to the params.
		with open(self.dir / "meta.json", "w") as f:
			json.dump(self.meta, f, indent=2, default=str)

	def telemetry(self, row: dict) -> None:
		self._tel.writerow([_fmt(row.get(c, "")) for c in TELEMETRY_COLUMNS])
		self.rows += 1
		self._maybe_flush()

	def event(self, source: str, event: str, detail: dict | str = "", host_ns: int = 0) -> None:
		text = json.dumps(detail, default=str) if isinstance(detail, dict) else str(detail)
		self._ev.writerow([host_ns or time.time_ns(), source, event, text])
		# Why: events are rare and precious — never lose one to a crash.
		self._ev_f.flush()

	def close(self, **extra) -> None:
		self.meta.update(extra, telemetry_rows=self.rows)
		self.write_meta()
		self._tel_f.close()
		self._ev_f.close()

	def _maybe_flush(self) -> None:
		now = time.monotonic()
		if now - self._last_flush > 1.0:
			self._tel_f.flush()
			self._last_flush = now


def telemetry_row(exp, scene, decision, segment: str, new_frame: bool) -> dict:
	"""Flatten Experiment state. Why: HUD scene is FOV mm, chase scene is rail mm."""
	gx, gy = exp._gantry.get_xy()
	gvx, gvy = exp._gantry.get_velocity()
	tx, ty = exp.prey_arena_xy()
	tpx, tpy = exp.pipeline.mm_to_px(tx, ty)
	row = {
		"host_ns": time.time_ns(), "new_frame": int(new_frame),
		"toy_x_mm": tx, "toy_y_mm": ty, "toy_x_px": tpx, "toy_y_px": tpy,
		"toy_rail_x_mm": gx, "toy_rail_y_mm": gy, "toy_rail_vx": gvx, "toy_rail_vy": gvy,
		"cmd_vx": decision.target_vx_mm_s if decision.enable_motion else 0.0,
		"cmd_vy": decision.target_vy_mm_s if decision.enable_motion else 0.0,
		"reason": decision.reason, "segment": segment,
		"trial_phase": exp.trial.phase.value,
	}
	if scene is not None:
		f = scene.ferret
		row.update(
			frame_index=scene.frame_index, camera_ts_ns=scene.camera_ts_ticks,
			ferret_valid=int(f.valid), ferret_x_mm=f.x_mm, ferret_y_mm=f.y_mm,
			ferret_x_px=f.x_px, ferret_y_px=f.y_px,
			ferret_conf=scene.quality.ferret_confidence,
		)
	return row


def _fmt(v) -> str:
	if isinstance(v, float):
		return f"{v:.3f}"
	return str(v)


def _git_commit() -> str:
	try:
		out = subprocess.run(
			["git", "rev-parse", "--short", "HEAD"],
			capture_output=True, text=True, timeout=2, cwd=Path(__file__).parent,
		)
		return out.stdout.strip()
	except (OSError, subprocess.SubprocessError):
		return ""
