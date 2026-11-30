"""Analysis must recover numbers planted in a synthetic ferret.

Why: before trusting a profile from the real animal, prove each metric on
data where the answer is known (accel, top speed, reaction delay, lead).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from characterize import metrics as M
from characterize.kinematics import differentiate, segments, sg_kernel
from characterize.synthetic import FerretModel, simulate_tracks


def _shuttle(v: float = 900.0, T: float = 60.0, seed: int = 0, dt: float = 0.005):
	"""Toy shuttling in x with random reverses, slow sine in y. Returns (toy_fn, events)."""
	rng = np.random.default_rng(seed)
	ev, xs, vs = [], [], []
	x, s, tn = 1000.0, 1.0, 2.0
	for t in np.arange(0, T, dt):
		if t > tn:
			s = -s
			ev.append(float(t))
			tn = t + rng.uniform(1.2, 2.5)
		if x > 1700:
			s = -1.0
		if x < 300:
			s = 1.0
		x += s * v * dt
		xs.append(x)
		vs.append(s * v)

	def toy(t):
		i = min(int(round(t / dt)), len(xs) - 1)
		return xs[i], 620 + 300 * math.sin(t * 0.9), vs[i], 270 * math.cos(t * 0.9)

	return toy, ev


def _kin(model: FerretModel, T: float = 60.0, noise: float = 1.0):
	toy, ev = _shuttle(T=T)
	tr = simulate_tracks(model, toy, T, fps=200.0, noise_mm=noise)
	t = np.asarray(tr["t"])
	k = differentiate(t, tr["x"], tr["y"], window_s=0.08)
	tk = differentiate(t, tr["toy_x"], tr["toy_y"], window_s=0.06)
	dist = np.hypot(np.asarray(tr["toy_x"]) - k.x, np.asarray(tr["toy_y"]) - k.y)
	return k, tk, dist, ev


def test_sg_kernel_exact_on_cubic():
	dt = 0.005
	t = np.arange(-10, 11) * dt
	y = 3 + 2 * t - 40 * t ** 2 + 500 * t ** 3
	for deriv, want in ((0, 3.0), (1, 2.0), (2, -80.0)):
		got = float(np.dot(sg_kernel(10, 3, deriv, dt), y))
		assert got == pytest.approx(want, abs=1e-6)


def test_segments_split_on_gap_and_invalid():
	t = np.array([0, 0.005, 0.01, 0.05, 0.055, 0.06, 0.065])
	valid = np.array([1, 1, 1, 1, 1, 0, 1], bool)
	assert segments(t, valid, 0.0125) == [(0, 3), (3, 5), (6, 7)]


def test_differentiate_recovers_constant_accel():
	t = np.arange(0, 2, 0.005)
	x = 0.5 * 4000 * t ** 2
	k = differentiate(t, x, np.zeros_like(t), window_s=0.08)
	mid = slice(50, -50)
	assert np.allclose(k.ax[mid], 4000, rtol=1e-6)
	assert np.allclose(k.vx[mid], 4000 * t[mid], rtol=1e-6)


def test_locomotion_recovers_top_speed_and_accel():
	m = FerretModel(vmax_mm_s=1100, amax_mm_s2=6000, reaction_s=0.12, lead_s=0.15, lunge_mm=400, stalk_mm_s=700)
	k, *_ = _kin(m)
	loc = M.locomotion(k)
	assert loc["speed_mm_s"]["p99"] == pytest.approx(1100, rel=0.05)
	# Why: 1 mm centroid jitter at 200 fps with an 80 ms window inflates p99 a little.
	assert loc["accel_mm_s2"]["p99"] == pytest.approx(6000, rel=0.25)
	assert loc["lateral_accel_mm_s2"]["p99"] < 6000 * 1.3


@pytest.mark.parametrize("react", [0.08, 0.12, 0.2])
def test_reaction_latency_recovers_planted_delay(react):
	m = FerretModel(vmax_mm_s=1500, amax_mm_s2=8000, reaction_s=react, lead_s=0.15, lunge_mm=500, stalk_mm_s=400)
	k, tk, dist, ev = _kin(m, T=90)
	lat = M.reaction_latency(k, tk, ev, dist)
	assert lat["n"] >= 20
	# Why: validated accuracy of the hinge fit across toy speeds is about ±40 ms.
	assert lat["pooled_s"] == pytest.approx(react, abs=0.045)


def test_pursuit_lead_recovers_planted_lead_without_delay():
	m = FerretModel(vmax_mm_s=1100, amax_mm_s2=6000, reaction_s=0.0, lead_s=0.15, lunge_mm=400, stalk_mm_s=700)
	k, tk, *_ = _kin(m)
	lead = M.pursuit_lead(k, tk)
	assert lead["lead_s"] == pytest.approx(0.15, abs=0.06)
	assert lead["angle_err_deg_at_lead"] < lead["angle_err_deg_pure_pursuit"]


def test_pure_pursuit_reads_near_zero_lead():
	m = FerretModel(vmax_mm_s=1100, amax_mm_s2=6000, reaction_s=0.0, lead_s=0.0, lunge_mm=400, stalk_mm_s=700)
	k, tk, *_ = _kin(m)
	assert M.pursuit_lead(k, tk)["lead_s"] <= 0.07


def test_bursts_find_standing_starts():
	t = np.arange(0, 6, 0.005)
	# Why: rest → 6 m/s² ramp to 1.2 m/s → hold → 6 m/s² stop → rest, twice.
	n = np.arange(400) * 0.005
	trap = np.minimum(np.minimum(n * 6000, 1200), np.maximum(0.0, (n[-1] - n) * 6000))
	v = np.concatenate([np.zeros(200), trap, np.zeros(200)] * 2)[: t.size]
	x = np.cumsum(v) * 0.005
	k = differentiate(t, x, np.zeros_like(x), window_s=0.06)
	b = M.bursts(k, dist=np.full(t.size, 300.0))
	assert len(b) == 2
	assert b[0]["peak_speed_mm_s"] == pytest.approx(1200, rel=0.03)
	assert b[0]["t_to_1000_s"] == pytest.approx(1000 / 6000, abs=0.03)
	assert b[0]["dist_at_onset_mm"] == 300.0


def test_contacts_report_distance_just_before_touch():
	t = np.arange(0, 3, 0.01)
	dist = np.where(t < 1.0, 400 - 250 * t, 0.0)
	dist = np.where(t > 2.0, 500.0, dist)
	merged = (t >= 1.0) & (t <= 2.0)
	valid = ~merged
	c = M.contacts(t, valid, merged, np.where(valid, dist, np.nan), np.where(valid, dist - 120, np.nan), contact_mm=120)
	assert c["count"] == 1
	assert c["centroid_dist_before_mm"]["p50"] == pytest.approx(152.5, abs=3)


def test_engagement_bouts():
	t = np.arange(0, 10, 0.01)
	chasing = (t % 4) < 2
	e = M.engagement(t, np.where(chasing, 600, 0), np.where(chasing, 300, 1500), np.ones(t.size, bool))
	assert e["bouts"] == 3
	assert e["bout_s"]["p50"] == pytest.approx(2.0, abs=0.05)


def test_gantry_response_lag_and_accel():
	t = np.arange(0, 6, 0.004)
	cmd = np.where((t % 2) < 1, 800.0, -800.0)
	enc = np.zeros_like(t)
	lag = int(0.05 / 0.004)
	for i in range(1, t.size):
		target = cmd[max(0, i - lag)]
		enc[i] = enc[i - 1] + np.clip(target - enc[i - 1], -2500 * 0.004, 2500 * 0.004)
	g = M.gantry_response(t, cmd, enc)
	assert g["accel_mm_s2"]["p99"] == pytest.approx(2500, rel=0.05)
	assert g["max_speed_mm_s"] == pytest.approx(800, rel=0.01)
	assert 0.04 <= g["lag_s"] <= 0.5
