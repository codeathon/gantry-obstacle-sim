"""Ferret behaviour script for the Sphero: which mode, for how long, at what ferret numbers.

	still:3,stalk:5,approach:5,sprint:10,orbit:6,zigzag:6,retreat:3,rest:auto,bouts:20

Mode targets come from the measured ferret (config/ferret_profile.json via load_profile);
the Sphero's own limits are applied later (sphero.emulator) and every cap is logged.
"""

from __future__ import annotations

from dataclasses import dataclass

from characterize.profile import FerretProfile

MODES = ("still", "stalk", "approach", "sprint", "orbit", "zigzag", "retreat", "rest", "bouts", "follow")
# Why a separate variant: just chase the toy at one steady speed, no ferret tactics, so the
# toy's response is measured against the simplest possible pursuer.
FOLLOW_SCRIPT = "still:3,follow:{s}"
DEFAULT_SCRIPT = "still:3,stalk:5,approach:5,sprint:10,orbit:6,zigzag:6,retreat:3,rest:auto,bouts:20"


@dataclass(frozen=True)
class Segment:
	mode: str
	duration_s: float


@dataclass(frozen=True)
class ModeTargets:
	"""What a ferret of this profile does in each mode (mm, mm/s, mm/s², s)."""

	label: str
	stalk_mm_s: float
	cruise_mm_s: float  # ordinary fast movement (p95): approach, orbit, zigzag, retreat
	chase_mm_s: float  # sustained chase (p99): engaged bouts
	peak_mm_s: float  # bursts / lunges
	accel_mm_s2: float  # ordinary starts
	lunge_accel_mm_s2: float
	lunge_mm: float
	capture_mm: float
	bout_s: float
	rest_s: float
	follow_mm_s: float = 0.0  # follow mode top speed; 0 = cruise
	follow_gap_mm: float = 300.0  # follow mode: the distance it trails the toy at

	def speed(self, mode: str, phase: str = "") -> float:
		if mode in ("still", "rest") or phase in ("rest", "cool", "lost"):
			return 0.0
		if phase == "lunge":
			return self.peak_mm_s
		if mode == "stalk":
			return self.stalk_mm_s
		if mode == "follow":
			return self.follow_mm_s or self.cruise_mm_s
		return self.chase_mm_s if mode == "bouts" else self.cruise_mm_s


def targets_from_profile(p: FerretProfile) -> ModeTargets:
	cruise = p.speed_p95_mm_s or p.max_speed_mm_s
	# Why stalk = half of ordinary fast movement: a slow, deliberate approach; the profile
	# has no separate stalking speed (not measured).
	return ModeTargets(
		label=p.label,
		stalk_mm_s=0.5 * cruise,
		cruise_mm_s=cruise,
		chase_mm_s=p.max_speed_mm_s,
		peak_mm_s=p.peak_speed_mm_s,
		accel_mm_s2=p.mean_accel_mm_s2 or 0.5 * p.max_accel_mm_s2,
		lunge_accel_mm_s2=p.max_accel_mm_s2,
		lunge_mm=p.lunge_distance_mm,
		capture_mm=p.capture_radius_mm,
		bout_s=p.engagement_bout_s or 1.0,
		rest_s=p.engagement_rest_s or 4.0,
	)


def parse_script(text: str, targets: ModeTargets, repeat: int = 1) -> list[Segment]:
	"""'mode:seconds,...'; 'auto' for rest = the profile's engagement rest."""
	out = []
	for item in text.split(","):
		mode, _, dur = item.strip().partition(":")
		if mode not in MODES:
			raise ValueError(f"unknown mode {mode!r}; use {', '.join(MODES)}")
		if dur in ("", "auto"):
			sec = targets.rest_s if mode == "rest" else 5.0
		else:
			sec = float(dur)
		out.append(Segment(mode, sec))
	return out * max(1, repeat)
