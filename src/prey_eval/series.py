"""Small helpers over recording rows (dicts of floats/str; None for empty cells)."""

from __future__ import annotations

import bisect
import math


def pct(values, ps=(50, 90)) -> dict:
	v = sorted(x for x in values if x is not None and math.isfinite(x))
	out = {"n": len(v)}
	for p in ps:
		out[f"p{p}"] = round(_q(v, p / 100), 4) if v else None
	out["max"] = round(v[-1], 4) if v else None
	return out


def _q(v: list[float], q: float) -> float:
	i = q * (len(v) - 1)
	lo = int(math.floor(i))
	hi = min(lo + 1, len(v) - 1)
	return v[lo] + (v[hi] - v[lo]) * (i - lo)


def running(rows: list[dict]) -> list[dict]:
	return [r for r in rows if r.get("trial_phase") == "running"]


def frames(rows: list[dict]) -> list[dict]:
	"""Rows of new camera frames where the test's tracker saw the ball."""
	return [r for r in rows if r.get("new_frame") and r.get("ball_valid") and r.get("ball_x") is not None]


def ferret_frames(rows: list[dict]) -> list[dict]:
	"""Rows of new camera frames where the chase stack reported a ferret."""
	return [r for r in rows if r.get("new_frame") and r.get("ferret_valid") and r.get("ferret_x") is not None]


def speeds(fr: list[dict], k: int = 3, xk: str = "ball_x", yk: str = "ball_y") -> list[tuple[float, float, float, float]]:
	"""(t_mid, vx, vy, index of the first frame) from k-frame differences. Why k > 1: a
	one-frame difference at 169 fps is mostly centroid noise."""
	out = []
	for i in range(len(fr) - k):
		a, b = fr[i], fr[i + k]
		dt = b["t_s"] - a["t_s"]
		# Why: skip across dropouts; a velocity over a gap is not one movement.
		if 1e-6 < dt < 0.1:
			out.append(((a["t_s"] + b["t_s"]) / 2, (b[xk] - a[xk]) / dt, (b[yk] - a[yk]) / dt, i))
	return out


def at_or_before(times: list[float], t: float) -> int:
	"""Index of the last time ≤ t (−1 if none)."""
	return bisect.bisect_right(times, t) - 1


def median(v) -> float | None:
	s = sorted(x for x in v if x is not None)
	if not s:
		return None
	n = len(s)
	return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
