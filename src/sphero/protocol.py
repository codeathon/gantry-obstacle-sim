"""Sphero driver contract and what each model can physically do.

Why a protocol: the chase test drives either a real Sphero over BLE (spherov2) or a
simulated one for dry runs, and the emulator must not care which.

Units: heading is the Sphero's own degrees (0 = where it was aimed at connect, clockwise
seen from above); speed is the raw 0–255 drive unit. Converting mm/s and camera angles to
these is calibration's job (sphero.calibration), never the driver's.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol


@dataclass(frozen=True)
class SpheroCaps:
	"""Physical limits. Nominal values until calibration measures speed and accel."""

	model: str
	max_speed_mm_s: float
	max_accel_mm_s2: float
	turn_rate_deg_s: float
	# Why: spherov2 sleeps this long after every BLE packet (ToyType.cmd_safe_interval),
	# so it is the fastest the drive command can change.
	cmd_interval_s: float
	diameter_mm: float
	measured: bool = False


# Why these numbers: top speed is Sphero's own spec sheet (Mini 1 m/s, BOLT/SPRK+ 2 m/s).
# Acceleration is not published; a rolling ball is traction-limited to roughly 0.15–0.25 g,
# so these are placeholders that calibration replaces with the measured rise time.
# Turn rate follows spherov2's spin() timing (Mini 0.5 s/rev, others 0.45 s/rev).
NOMINAL_CAPS: dict[str, SpheroCaps] = {
	"Sphero Mini": SpheroCaps("Sphero Mini", 1000.0, 1500.0, 720.0, 0.12, 42.0),
	"Sphero BOLT": SpheroCaps("Sphero BOLT", 2000.0, 2000.0, 800.0, 0.075, 73.0),
	"SPRK/2.0": SpheroCaps("SPRK/2.0", 2000.0, 2000.0, 800.0, 0.06, 73.0),
}
MODEL_ALIASES = {"mini": "Sphero Mini", "bolt": "Sphero BOLT", "sprk": "SPRK/2.0", "sprk+": "SPRK/2.0"}


def caps_for(model: str) -> SpheroCaps:
	key = MODEL_ALIASES.get(model.strip().lower(), model)
	if key in NOMINAL_CAPS:
		return NOMINAL_CAPS[key]
	# Why: an unknown toy type still gets the most conservative limits, not a crash.
	return replace(NOMINAL_CAPS["Sphero Mini"], model=model)


class SpheroDriver(Protocol):
	model: str
	name: str

	def connect(self) -> None: ...

	def close(self) -> None: ...

	def roll(self, heading_deg: float, speed: int) -> None:
		"""Non-blocking: the newest command wins; older unsent ones are dropped."""

	def stop(self) -> None: ...

	def set_led(self, r: int, g: int, b: int) -> None: ...

	def battery_pct(self) -> float | None:
		"""Last known charge (0–100), None until the first reading."""
