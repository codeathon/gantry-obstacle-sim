"""Sphero heading and speed calibration from the overhead camera.

A Sphero's heading 0 is wherever it was aimed when it connected, so every run drives a
short square (four legs at 0/90/180/270°) and measures each leg's direction with the
camera: that gives the camera angle of heading 0 and whether the Sphero's clockwise is the
image's clockwise. A full calibration (--calibrate) repeats the square at several drive
levels and stores mm/s per speed unit, the top speed the arena allows, the acceleration
and the command → motion delay in config/sphero_calibration.json.

Angles here are camera/arena angles: degrees from +x toward +y with y pointing down the
image (the arena mm frame of TrackingPipeline), so "course" = atan2(vy, vx).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

MIN_ROLL_UNITS = 30  # slowest level FULL_LEVELS drives; below it a Mini may not roll
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "sphero_calibration.json"


@dataclass
class Leg:
	heading: float  # Sphero units (deg)
	units: int
	t_cmd: float
	samples: list[tuple[float, float, float]] = field(default_factory=list)  # (t, x, y) camera
	frames: int = 0  # camera frames during the leg, detected or not
	# Why: the ferret detector's own track of the ball, for the pre-run tracking check.
	stack: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class LegStats:
	course_deg: float
	speed_mm_s: float
	accel_mm_s2: float | None
	onset_s: float | None


@dataclass
class Calibration:
	sphero: str
	model: str
	heading_zero_deg: float  # camera course of Sphero heading 0
	handedness: int  # +1: Sphero heading clockwise ↔ camera course increasing
	speed_table: list[tuple[int, float]]  # (units, mm/s) ascending
	max_speed_mm_s: float
	max_accel_mm_s2: float | None
	response_s: float | None  # roll posted → camera sees it move (median)
	residual_deg: float
	measured: str = ""
	# Learned on camera by sphero.command.Commander while driving, kept between runs. Why:
	# the square's aim fit came out ~20° off on every rig run (8 Dec 2026: +21.5°, +18.5°),
	# so the error is the method's, not the connect's; starting from it, a run steers right
	# from its first move instead of after a second or more of straight rolling.
	heading_trim_deg: float = 0.0

	def course_to_heading(self, course_deg: float) -> float:
		return (self.handedness * (course_deg - self.heading_zero_deg)) % 360.0

	def heading_to_course(self, heading: float) -> float:
		return (self.heading_zero_deg + self.handedness * heading) % 360.0

	def units_for(self, mm_s: float) -> int:
		"""Drive units for a speed, linear between measured points; 0 for ≤ 0."""
		if mm_s <= 0.0 or not self.speed_table:
			return 0
		pts = [(0, 0.0)] + [p for p in self.speed_table if p[1] > 0]
		units = int(pts[-1][0])
		for (u0, v0), (u1, v1) in zip(pts, pts[1:]):
			if mm_s <= v1:
				units = int(round(u0 + (u1 - u0) * (mm_s - v0) / max(v1 - v0, 1e-6)))
				break
		# Why a floor: a Mini does not roll below ~25–30 units (more against a wall), so slow
		# commands interpolated from (0, 0) left the ball sitting still.
		return max(units, min(MIN_ROLL_UNITS, int(pts[-1][0])))

	def with_heading(self, other: "Calibration") -> "Calibration":
		"""Stored speed table + this run's aim (the aim changes every time it connects)."""
		d = asdict(self)
		d.update(heading_zero_deg=other.heading_zero_deg, handedness=other.handedness,
			residual_deg=other.residual_deg, measured=other.measured)
		# Why keep the stored trim: the new fit carries the same bias the trim corrects.
		return Calibration(**d)


# --------------------------------------------------------------------------- leg analysis

def _speeds(s: list[tuple[float, float, float]], k: int = 3) -> list[tuple[float, float]]:
	"""(t, speed) by k-frame differences. Why k>1: one-frame differences at 169 fps are
	mostly centroid noise."""
	out = []
	for a, b in zip(s, s[k:]):
		dt = b[0] - a[0]
		if dt > 1e-6:
			out.append(((a[0] + b[0]) / 2, math.hypot(b[1] - a[1], b[2] - a[2]) / dt))
	return out


def leg_stats(leg: Leg, moved_mm: float = 10.0) -> LegStats | None:
	s = leg.samples
	if len(s) < 8:
		return None
	x0, y0 = s[0][1], s[0][2]
	onset = next((t - leg.t_cmd for t, x, y in s if math.hypot(x - x0, y - y0) > moved_mm), None)
	tail = s[len(s) // 3:]
	dx, dy = tail[-1][1] - tail[0][1], tail[-1][2] - tail[0][2]
	dt = tail[-1][0] - tail[0][0]
	if dt <= 0 or math.hypot(dx, dy) < moved_mm:
		return None
	v = [sp for _, sp in _speeds(tail)]
	steady = sorted(v)[len(v) // 2] if v else math.hypot(dx, dy) / dt
	return LegStats(math.degrees(math.atan2(dy, dx)) % 360.0, steady, _accel(s, steady), onset)


def _accel(s, steady: float) -> float | None:
	# Why: rise time 10 % → 90 % of the steady speed; a derivative of noisy speed is worse.
	sp = _speeds(s)
	t10 = next((t for t, v in sp if v >= 0.1 * steady), None)
	t90 = next((t for t, v in sp if v >= 0.9 * steady), None)
	if t10 is None or t90 is None or t90 <= t10:
		return None
	return 0.8 * steady / (t90 - t10)


def _circ_mean(angles: list[float]) -> tuple[float, float]:
	"""(mean deg, rms deviation deg)."""
	c = sum(math.cos(math.radians(a)) for a in angles)
	s = sum(math.sin(math.radians(a)) for a in angles)
	m = math.degrees(math.atan2(s, c)) % 360.0
	dev = [((a - m + 180.0) % 360.0) - 180.0 for a in angles]
	return m, math.sqrt(sum(d * d for d in dev) / len(dev))


def fit_heading(stats: list[tuple[float, LegStats]]) -> tuple[float, int, float]:
	"""Legs as (sphero heading, stats) → (heading_zero_deg, handedness, residual_deg)."""
	if not stats:
		raise ValueError("no usable calibration legs: the camera never saw the Sphero move. Check it "
			"is awake and charged, and that it was out of view while the empty arena was learned "
			"(or use --no-lift when nobody is at the rig).")
	best = None
	for hand in (1, -1):
		zero, res = _circ_mean([st.course_deg - hand * h for h, st in stats])
		if best is None or res < best[2]:
			best = (zero, hand, res)
	return best


def fit_calibration(legs: list[Leg], sphero: str, model: str) -> Calibration:
	stats = [(leg.heading, leg.units, st) for leg in legs if (st := leg_stats(leg)) is not None]
	zero, hand, res = fit_heading([(h, st) for h, _, st in stats])
	table = {}
	for _, u, st in stats:
		table.setdefault(u, []).append(st.speed_mm_s)
	speed_table = _rising(sorted((u, _median(v)) for u, v in table.items()))
	accels = [st.accel_mm_s2 for _, _, st in stats if st.accel_mm_s2]
	onsets = [st.onset_s for _, _, st in stats if st.onset_s is not None]
	return Calibration(
		sphero=sphero, model=model, heading_zero_deg=zero, handedness=hand,
		speed_table=speed_table, max_speed_mm_s=max(v for _, v in speed_table),
		max_accel_mm_s2=_median(accels) if accels else None,
		response_s=_median(onsets) if onsets else None, residual_deg=res,
		measured=time.strftime("%Y-%m-%d %H:%M:%S"),
	)


def _rising(table: list[tuple[int, float]]) -> list[tuple[int, float]]:
	"""Drop levels slower than a lower level. Why: the fastest square runs out of floor
	before the ball reaches its speed (rig, 8 Dec 2026: 150 units 474 mm/s, 200 units 409),
	and a falling table makes units_for() pick the wrong level above ~400 mm/s."""
	out: list[tuple[int, float]] = []
	for u, v in table:
		if not out or v > out[-1][1]:
			out.append((u, v))
	return out


def calibration_problems(cal: Calibration, full: bool) -> list[str]:
	"""Why: a run of 3 Dec 2026 stored 100 units = 3 mm/s and a 43° aim error (ball pinned
	on a wall, tracker on a ghost) and then drove the whole chase on it. Refuse such a fit."""
	out = []
	if cal.residual_deg > 20.0:
		out.append(f"heading legs disagree by {cal.residual_deg:.0f}° (want under 20°)")
	if full:
		v = [mm for _, mm in cal.speed_table]
		if len(v) < 2 or any(b < 0.8 * a for a, b in zip(v, v[1:])):
			out.append("speed does not rise with drive level: " + ", ".join(f"{u}→{mm:.0f}" for u, mm in cal.speed_table))
		if cal.max_speed_mm_s < 200.0:
			out.append(f"top speed {cal.max_speed_mm_s:.0f} mm/s (a Mini should reach 400+)")
	return out


def _median(v: list[float]) -> float:
	s = sorted(v)
	n = len(s)
	return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# --------------------------------------------------------------------------- storage

def load_calibration(name: str, path: Path | None = None) -> Calibration | None:
	p = path or DEFAULT_PATH
	if not p.exists():
		return None
	raw = json.loads(p.read_text()).get("by_name", {}).get(name)
	if raw is None:
		return None
	raw["speed_table"] = [tuple(x) for x in raw["speed_table"]]
	return Calibration(**raw)


def save_calibration(cal: Calibration, path: Path | None = None) -> Path:
	p = path or DEFAULT_PATH
	data = json.loads(p.read_text()) if p.exists() else {
		"_about": "Sphero speed/heading calibration from tools/sphero_chase_test.py --calibrate. "
			"heading_zero_deg changes every connect and is re-measured each run.",
		"by_name": {}}
	data["by_name"][cal.sphero] = asdict(cal)
	p.parent.mkdir(parents=True, exist_ok=True)
	p.write_text(json.dumps(data, indent=2))
	return p
