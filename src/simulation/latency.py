"""Measured camera → OpenCV → Zaber loop timing for this rig.

Why its own file: tools/loop_latency_test.py measures these on the real hardware and
tools/import_loop_latency.py rewrites config/loop_latency.json, so a new toy, tape, camera
or USB adapter is a re-run and an import — not a hunt for literals in sim.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# Why: the ferret detector ignores a disc around the encoder toy; 150 mm is what the lab
# toy needed before it was measured. A measured toy only ever widens it.
FERRET_EXCLUDE_FLOOR_MM = 150.0
# Why: toy shadow and the encoder→pixel calibration error, on top of the measured toy.
FERRET_EXCLUDE_MARGIN_MM = 30.0


def default_latency_path() -> Path:
	return Path(__file__).resolve().parents[2] / "config" / "loop_latency.json"


@dataclass(frozen=True)
class LoopLatency:
	"""Medians (ms) of each stage, measured with the toy on the Y axis."""

	capture_ms: float  # exposure start → frame in host memory (includes exposure)
	exposure_ms: float  # exposure used when capture_ms was measured
	detect_ms: float  # OpenCV toy-marker detection on one frame
	decide_ms: float  # frame received → command written to the port
	command_rtt_ms: float  # command written → X-MCC reply
	motion_onset_ms: float  # command written → encoder shows motion (accel build-up removed)
	toy_lag_ms: float  # carriage starts → toy on the floor visibly follows
	toy_error_mm: float  # p90 |toy − carriage| while moving
	toy_diameter_mm: float | None  # footprint the camera sees (marker run), if measured
	frame_interval_ms: float
	axis: str
	measured: str
	source: str

	@property
	def frame_to_motion_ms(self) -> float:
		"""Exposure of the frame we act on → carriage moving."""
		return self.capture_ms + self.detect_ms + self.decide_ms + self.motion_onset_ms

	@property
	def frame_to_toy_ms(self) -> float:
		"""Exposure of the frame we act on → toy visibly moving (what the ferret sees)."""
		return self.frame_to_motion_ms + self.toy_lag_ms

	@property
	def usb_transfer_ms(self) -> float:
		# Why: CameraTiming adds its own exposure; keep only readout + USB + driver.
		return max(0.0, self.capture_ms - self.exposure_ms)

	def ferret_exclude_mm(self) -> float:
		toy_r = (self.toy_diameter_mm or 0.0) / 2.0
		need = toy_r + self.toy_error_mm + FERRET_EXCLUDE_MARGIN_MM
		return max(FERRET_EXCLUDE_FLOOR_MM, need)


def load_loop_latency(path: Path | None = None) -> LoopLatency | None:
	p = path or default_latency_path()
	if not p.exists():
		return None
	raw = json.loads(p.read_text(encoding="utf-8"))
	m = raw["median_ms"]
	toy = raw.get("toy", {})
	return LoopLatency(
		capture_ms=float(m["capture"]),
		exposure_ms=float(raw["camera"]["exposure_ms"]),
		detect_ms=float(m["detect"]),
		decide_ms=float(m["decide"]),
		command_rtt_ms=float(m["command_rtt"]),
		motion_onset_ms=float(m["motion_onset"]),
		toy_lag_ms=float(toy.get("lag_ms", 0.0)),
		toy_error_mm=float(toy.get("error_p90_mm", 0.0)),
		toy_diameter_mm=toy.get("diameter_mm"),
		frame_interval_ms=float(raw["camera"]["frame_interval_ms"]),
		axis=str(raw.get("axis", "Y")),
		measured=str(raw.get("measured", "")),
		source=str(raw.get("source", "")),
	)
