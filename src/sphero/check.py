"""Pre-run check: is the Sphero tracked cleanly by the ferret detector on the striped floor?

Why: AnimalDetector is a background difference. On the arena's ~52 mm stripes a small grey
object only differs from the floor over the dark stripes, so its centroid snaps by a stripe
as it rolls. A bright marker (white, ~193 grey vs the floor's ~172 max) tracks cleanly.
A snapping "ferret" would make every response and accuracy number in the chase test noise.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

SNAP_ADVICE = ("The Sphero's centroid snaps or jitters against the striped floor. Make it contrast "
	"with every stripe: a white shell/cover (grey ~193 vs floor max ~172) or a uniformly dark "
	"one, light the arena evenly, then re-run.")
GHOST_ADVICE = ("The ferret detector followed a different blob than the ball: the ghost a "
	"parked object leaves once it moves (its background keeps learning, lr 0.002/frame), or the "
	"toy outside its ignore disc. A real ferret that stops and goes triggers the same.")
LONE_ADVICE = ("The ferret detector missed the ball while the test's own tracker saw it. With the toy "
	"parked, AnimalDetector has learned the toy into its background and drops the only blob it "
	"sees as 'the toy' — a lone ferret is dropped the same way. --lone-blob-is-ferret runs the "
	"stack without that rule; the default measures the stack as it is.")


@dataclass
class CheckResult:
	ok: bool
	detect_rate: float  # valid frames / frames while still and rolling
	still_jitter_mm: float  # RMS about the mean while parked
	line_residual_p95_mm: float  # rolling: distance from a straight constant-speed path
	line_residual_max_mm: float
	stripe_pitch_mm: float
	problems: list[str]
	advice: str = ""
	# Why info, not a failure: the detector's background learning fades any still object
	# (a still ferret too); this says how long a parked ball stays tracked.
	fade_s: float | None = None
	wrong_blob_frames: int = 0

	def as_dict(self) -> dict:
		return asdict(self)


def _rms_about_mean(pts) -> float:
	if len(pts) < 2:
		return 0.0
	mx = sum(p[0] for p in pts) / len(pts)
	my = sum(p[1] for p in pts) / len(pts)
	return math.sqrt(sum((p[0] - mx) ** 2 + (p[1] - my) ** 2 for p in pts) / len(pts))


def _line_residuals(samples) -> list[float]:
	"""Residuals of x(t), y(t) from least-squares lines (steady part of a leg)."""
	n = len(samples)
	if n < 6:
		return []
	t = [s[0] for s in samples]
	mt = sum(t) / n
	var = sum((ti - mt) ** 2 for ti in t) or 1e-9
	fits = []
	for k in (1, 2):
		v = [s[k] for s in samples]
		mv = sum(v) / n
		slope = sum((ti - mt) * (vi - mv) for ti, vi in zip(t, v)) / var
		fits.append([mv + slope * (ti - mt) for ti in t])
	return [math.hypot(s[1] - fx, s[2] - fy) for s, fx, fy in zip(samples, *fits)]


def _paired(leg, far_mm: float):
	"""Stack samples split by whether they sit on the ball (test tracker, same frame)."""
	ball = {t: (x, y) for t, x, y in leg.samples}
	on, off = [], 0
	for t, x, y in leg.stack:
		b = ball.get(t)
		if b is not None and math.hypot(x - b[0], y - b[1]) > far_mm:
			off += 1
		else:
			on.append((t, x, y))
	return on, off


def check_tracking(still: list[tuple[float, float] | None], legs, stripe_pitch_mm: float = 52.0,
		min_rate: float = 0.95, max_jitter_frac: float = 0.1, snap_frac: float = 0.4,
		lone_blob_rule: bool = True, far_mm: float = 100.0) -> CheckResult:
	"""Of the chase stack's ferret track: still = positions (None = not detected) while
	parked; legs = calibration legs (.stack = stack track, .samples = the test's tracker)."""
	seen = [p for p in still if p is not None]
	frames = len(still) + sum(max(leg.frames, len(leg.stack)) for leg in legs)
	res, wrong, on_ball = [], 0, 0
	for leg in legs:
		on, off = _paired(leg, far_mm)
		wrong, on_ball = wrong + off, on_ball + len(on)
		# Why: skip the first third (acceleration) — a curve there is not a snap.
		res += _line_residuals(on[len(on) // 3:])
	rate = (len(seen) + on_ball) / frames if frames else 0.0
	res.sort()
	p95 = res[int(0.95 * (len(res) - 1))] if res else 0.0
	worst = res[-1] if res else 0.0
	jitter = _rms_about_mean(seen)
	problems = _problems(rate, min_rate, jitter, max_jitter_frac * stripe_pitch_mm, worst,
		snap_frac * stripe_pitch_mm, wrong, bool(res))
	advice = []
	if rate < min_rate and lone_blob_rule:
		advice.append(LONE_ADVICE)
	if worst > snap_frac * stripe_pitch_mm or jitter > max_jitter_frac * stripe_pitch_mm:
		advice.append(SNAP_ADVICE)
	if wrong:
		advice.append(GHOST_ADVICE)
	if problems:
		advice.append("The run continues and is marked check_ok=0 (--strict-check stops instead).")
	out = CheckResult(not problems, rate, jitter, p95, worst, stripe_pitch_mm, problems, " ".join(advice))
	out.wrong_blob_frames = wrong
	return out


def _problems(rate, min_rate, jitter, max_jitter, worst, max_res, wrong, rolled) -> list[str]:
	out = []
	if rate < min_rate:
		out.append(f"ferret detector on the ball in {rate:.0%} of frames (need {min_rate:.0%})")
	if wrong:
		out.append(f"ferret detector reported another blob (ghost/toy) in {wrong} frames")
	if jitter > max_jitter:
		out.append(f"parked centroid jitters {jitter:.1f} mm RMS (max {max_jitter:.1f})")
	if worst > max_res:
		out.append(f"rolling centroid leaves a straight line by {worst:.0f} mm (> {max_res:.0f} mm: stripe snapping)")
	if not rolled:
		out.append("no rolling samples on the ball from the ferret detector")
	return out
