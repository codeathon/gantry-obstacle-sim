"""Smoothed derivatives of a centroid track.

Why: acceleration is a second derivative — 1 px of jitter at 200 fps is
~200 mm/s of speed noise and ~40 m/s² of accel noise. A Savitzky–Golay fit
over a short window (default 40 ms) keeps real lunges and kills the jitter.
Gaps (lost frames, merges) split the track so nothing is smoothed across them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sg_kernel(half: int, order: int, deriv: int, dt: float) -> np.ndarray:
	"""SG convolution weights for the centre sample. Why: no scipy dependency."""
	x = np.arange(-half, half + 1, dtype=float)
	A = np.vander(x, order + 1, increasing=True)
	coef = np.linalg.pinv(A)[deriv]
	fact = float(np.prod(np.arange(1, deriv + 1))) if deriv else 1.0
	return coef * fact / (dt ** deriv)


def segments(t: np.ndarray, valid: np.ndarray, max_gap_s: float) -> list[tuple[int, int]]:
	"""[start, stop) runs of valid samples with no time gap above max_gap_s."""
	runs: list[tuple[int, int]] = []
	start = None
	for i in range(len(t)):
		ok = bool(valid[i])
		if ok and start is not None and t[i] - t[i - 1] > max_gap_s:
			runs.append((start, i))
			start = i
		elif ok and start is None:
			start = i
		elif not ok and start is not None:
			runs.append((start, i))
			start = None
	if start is not None:
		runs.append((start, len(t)))
	return runs


@dataclass
class Kin:
	t: np.ndarray
	x: np.ndarray
	y: np.ndarray
	vx: np.ndarray
	vy: np.ndarray
	ax: np.ndarray
	ay: np.ndarray
	dt: float

	@property
	def speed(self) -> np.ndarray:
		return np.hypot(self.vx, self.vy)

	@property
	def a_tan(self) -> np.ndarray:
		"""Along-track accel (+ speeding up, − braking)."""
		s = np.maximum(self.speed, 1e-6)
		return (self.vx * self.ax + self.vy * self.ay) / s

	@property
	def a_lat(self) -> np.ndarray:
		"""Sideways (turning) accel, unsigned."""
		s = np.maximum(self.speed, 1e-6)
		return np.abs(self.vx * self.ay - self.vy * self.ax) / s

	@property
	def turn_rate_deg_s(self) -> np.ndarray:
		return np.degrees(self.a_lat / np.maximum(self.speed, 1e-6))


def differentiate(t, x, y, valid=None, window_s: float = 0.04, order: int = 3,
		max_gap_factor: float = 2.5) -> Kin:
	"""Per-segment SG smoothing on the median frame interval. NaN outside segments."""
	t = np.asarray(t, float)
	x = np.asarray(x, float)
	y = np.asarray(y, float)
	valid = np.isfinite(x) & np.isfinite(y) if valid is None else (np.asarray(valid, bool) & np.isfinite(x) & np.isfinite(y))
	dts = np.diff(t[valid]) if valid.sum() > 1 else np.array([0.005])
	dt = float(np.median(dts[dts > 0])) if np.any(dts > 0) else 0.005
	half = max(order // 2 + 1, int(round(window_s / dt / 2)))
	out = {k: np.full(len(t), np.nan) for k in ("x", "y", "vx", "vy", "ax", "ay")}
	kern = [sg_kernel(half, order, d, dt) for d in (0, 1, 2)]
	for a, b in segments(t, valid, dt * max_gap_factor):
		if b - a < 2 * half + 1:
			continue
		for src, names in ((x, ("x", "vx", "ax")), (y, ("y", "vy", "ay"))):
			seg = src[a:b]
			for k, name in zip(kern, names):
				# Why: 'valid' mode → only samples with a full window get a value.
				out[name][a + half:b - half] = np.convolve(seg, k[::-1], mode="valid")
	return Kin(t, out["x"], out["y"], out["vx"], out["vy"], out["ax"], out["ay"], dt)


def resample(t_src, values, t_dst) -> np.ndarray:
	"""Linear interpolation that leaves NaN outside the source span."""
	t_src = np.asarray(t_src, float)
	v = np.asarray(values, float)
	ok = np.isfinite(v)
	if ok.sum() < 2:
		return np.full(len(t_dst), np.nan)
	out = np.interp(t_dst, t_src[ok], v[ok])
	out[(t_dst < t_src[ok][0]) | (t_dst > t_src[ok][-1])] = np.nan
	return out
