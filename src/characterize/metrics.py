"""Behavioural numbers from a smoothed ferret track + toy track.

Each function takes plain arrays so it can be unit-tested on synthetic data
with planted values (see test/characterize). Distances mm, times s.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from characterize.kinematics import Kin


def pct(a, qs=(50, 90, 95, 99)) -> dict:
	a = np.asarray(a, float)
	a = a[np.isfinite(a)]
	if a.size == 0:
		return {"n": 0}
	out = {f"p{q}": float(np.percentile(a, q)) for q in qs}
	out.update(max=float(a.max()), n=int(a.size))
	return out


def locomotion(k: Kin, moving_mm_s: float = 200.0, stretch_ok=None) -> dict:
	"""Speed, accel, braking, sideways accel and turn rate distributions."""
	s = k.speed
	at = k.a_tan
	ok = np.isfinite(at) if stretch_ok is None else (np.isfinite(at) & stretch_ok)
	mov = ok & (s > moving_mm_s)
	return {
		"speed_mm_s": pct(s),
		"accel_mm_s2": pct(np.where(ok & (at > 0), at, np.nan)),
		"decel_mm_s2": pct(np.where(ok & (at < 0), -at, np.nan)),
		"lateral_accel_mm_s2": pct(np.where(mov, k.a_lat, np.nan)),
		"turn_rate_deg_s": pct(np.where(mov, k.turn_rate_deg_s, np.nan)),
	}


def bursts(k: Kin, dist=None, lo: float = 150.0, hi: float = 600.0, heading_ok=None) -> list[dict]:
	"""Rest/slow → fast transitions. Why: peak accel from a standing start, lunge onset distance."""
	s = k.speed
	out: list[dict] = []
	i, n = 0, len(s)
	while i < n:
		if not (np.isfinite(s[i]) and s[i] < lo):
			i += 1
			continue
		j = i
		while j < n and np.isfinite(s[j]) and s[j] < hi:
			j += 1
		if j >= n or not np.isfinite(s[j]):
			i = j + 1
			continue
		onset = _last_below(s, i, j, lo)
		end = _burst_end(s, j, lo)
		seg = slice(onset, end)
		out.append({
			"t_onset": float(k.t[onset]),
			"peak_speed_mm_s": float(np.nanmax(s[seg])),
			"peak_accel_mm_s2": float(np.nanmax(k.a_tan[seg])),
			"t_to_1000_s": _time_to(k.t, s, onset, end, 1000.0),
			"dist_at_onset_mm": float(dist[onset]) if dist is not None else math.nan,
			"toward_toy": bool(heading_ok[min(onset + 3, end - 1)]) if heading_ok is not None else False,
		})
		i = end
	return out


def _last_below(s, i: int, j: int, lo: float) -> int:
	k = j
	while k > i and s[k] >= lo:
		k -= 1
	return k


def _burst_end(s, j: int, lo: float) -> int:
	k = j
	while k < len(s) and np.isfinite(s[k]) and s[k] >= lo:
		k += 1
	return k


def _time_to(t, s, a: int, b: int, v: float) -> float:
	hit = np.nonzero(s[a:b] >= v)[0]
	return float(t[a + hit[0]] - t[a]) if hit.size else math.nan


def reaction_latency(k: Kin, toy: Kin, event_times, dist=None, engage_mm: float = 1000.0,
		pre_s: float = 0.1, post_s: float = 0.45, max_lat_s: float = 0.4) -> dict:
	"""Time from a toy maneuver until the ferret's velocity starts to follow it.

	Why: the ferret's velocity along the toy's change of direction is flat,
	then ramps once it reacts. A hinge fit (flat → line) finds that knee.
	Centred smoothing rounds the knee symmetrically, so the fitted knee is
	unbiased — a threshold on smoothed accel fires early by ~half a window.
	Returns per-event fits and one fit of the event-triggered average.
	"""
	lags = np.arange(-pre_s, post_s, k.dt)
	curves, per = [], []
	for te in event_times:
		c = _projected_response(k, toy, te, lags, dist, engage_mm)
		if c is None:
			continue
		curves.append(c)
		lat, gain = _hinge(lags, c, max_lat_s)
		if gain > 0:
			per.append(lat)
	if not curves:
		return {"n": 0, "values": []}
	with warnings.catch_warnings():
		# Why: lags where every event dropped out are NaN by design.
		warnings.simplefilter("ignore", RuntimeWarning)
		eta = np.nanmean(np.stack(curves), axis=0)
	lat, gain = _hinge(lags, eta, max_lat_s)
	return {"pooled_s": lat if gain > 0 else math.nan, "n": len(curves),
		**pct(per, (10, 25, 50, 75, 90)), "values": [round(v, 4) for v in per]}


def _projected_response(k: Kin, toy: Kin, te: float, lags, dist, engage_mm: float):
	i0 = int(np.searchsorted(k.t, te))
	if i0 >= len(k.t):
		return None
	if dist is not None:
		# Why: ferret may be untracked on the exact event frame; use the nearest 50 ms.
		w = dist[max(0, i0 - int(0.05 / k.dt)):i0 + 1]
		if not np.any(w[np.isfinite(w)] < engage_mm):
			return None
	tb, ta = te - 0.05, te + 0.2
	vb = np.array([np.interp(tb, toy.t, toy.vx), np.interp(tb, toy.t, toy.vy)])
	va = np.array([np.interp(ta, toy.t, toy.vx), np.interp(ta, toy.t, toy.vy)])
	dv = va - vb
	n = float(np.hypot(*dv))
	if not np.isfinite(n) or n < 100.0:
		return None
	u = dv / n
	vx = np.interp(te + lags, k.t, k.vx, left=np.nan, right=np.nan)
	vy = np.interp(te + lags, k.t, k.vy, left=np.nan, right=np.nan)
	c = vx * u[0] + vy * u[1]
	# Why: need a baseline and most of the response; short dropouts are fine.
	if np.isfinite(c[lags < 0]).mean() < 0.6 or np.isfinite(c).mean() < 0.6:
		return None
	return c - np.nanmean(c[lags < 0])


def _hinge(lags, c, max_lat_s: float) -> tuple[float, float]:
	"""Knee of y = b + g·clip(lag − L, 0, R). Returns (L, g).

	Why the plateau R: once the ferret reaches its new velocity the ramp
	stops; a straight hinge would bend toward that and pull the knee early.
	"""
	ok = np.isfinite(c)
	x, y = lags[ok], c[ok]
	best = (math.nan, 0.0, math.inf)
	for R in (0.06, 0.1, 0.15, 0.22, 0.3, 0.45):
		for L in np.arange(0.0, max_lat_s, 0.0025):
			h = np.clip(x - L, 0.0, R)
			hm = h.mean()
			var = float(np.sum((h - hm) ** 2))
			if var < 1e-9:
				continue
			g = float(np.sum((h - hm) * (y - y.mean())) / var)
			sse = float(np.sum((y - y.mean() - g * (h - hm)) ** 2))
			if sse < best[2]:
				best = (float(L), g, sse)
	return best[0], best[1]


def pursuit_lead(k: Kin, toy: Kin, min_speed: float = 300.0, dist_range=(150.0, 1500.0),
		taus=None) -> dict:
	"""Which future toy position the ferret runs at.

	Why: pure pursuit (τ=0) vs interception (τ>0) decides which adversary the
	keep-away tests must beat. τ* minimises the mean angle between the
	ferret's velocity and the line to (toy + toy_v·τ).
	"""
	taus = np.arange(0.0, 0.81, 0.02) if taus is None else np.asarray(taus)
	dist = np.hypot(toy.x - k.x, toy.y - k.y)
	sel = (k.speed > min_speed) & (toy.speed > 100.0) & (dist > dist_range[0]) & (dist < dist_range[1])
	sel &= np.isfinite(toy.vx) & np.isfinite(k.vx)
	if sel.sum() < 20:
		return {"n": int(sel.sum())}
	hv = np.arctan2(k.vy[sel], k.vx[sel])
	errs = []
	for tau in taus:
		gx = toy.x[sel] + toy.vx[sel] * tau - k.x[sel]
		gy = toy.y[sel] + toy.vy[sel] * tau - k.y[sel]
		d = np.angle(np.exp(1j * (np.arctan2(gy, gx) - hv)))
		errs.append(float(np.degrees(np.mean(np.abs(d)))))
	best = int(np.argmin(errs))
	return {
		"lead_s": float(taus[best]), "angle_err_deg_at_lead": errs[best],
		"angle_err_deg_pure_pursuit": errs[0], "n": int(sel.sum()),
		"curve": {f"{tau:.2f}": e for tau, e in zip(taus, errs)},
	}


def contacts(t, valid, merged, dist, nose_dist, contact_mm: float = 120.0, lookback_s: float = 0.2) -> dict:
	"""Contact episodes: blob merged with the toy, or centroids within contact_mm.

	Why: the reach we must stay outside of is the distance just before
	contact — centroid (what tracking sees) and nose (what grabs).
	"""
	t = np.asarray(t, float)
	near = np.asarray(merged, bool) | (np.asarray(valid, bool) & (np.asarray(dist, float) < contact_mm))
	starts = np.nonzero(near & ~np.r_[False, near[:-1]])[0]
	cent, nose = [], []
	for s in starts:
		w = (t >= t[s] - lookback_s) & (t < t[s]) & np.asarray(valid, bool)
		if w.any():
			cent.append(float(np.nanmin(np.asarray(dist)[w])))
			nose.append(float(np.nanmin(np.asarray(nose_dist)[w])))
	span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
	return {
		"count": int(len(starts)),
		"per_min": float(len(starts) / span * 60.0) if span > 0 else 0.0,
		"centroid_dist_before_mm": pct(cent, (10, 50, 90)),
		"nose_dist_before_mm": pct(nose, (10, 50, 90)),
		"merged_frac": float(np.mean(merged)) if len(merged) else 0.0,
	}


def engagement(t, speed, dist, toward, engage_mm: float = 800.0, gap_s: float = 0.5) -> dict:
	"""Bouts of chasing vs not. Why: the play layer should keep these going."""
	t = np.asarray(t, float)
	eng = (np.asarray(dist) < engage_mm) & (((np.asarray(speed) > 150.0) & np.asarray(toward)) | (np.asarray(dist) < 200.0))
	eng = np.where(np.isfinite(np.asarray(dist, float)), eng, False)
	bouts = _bouts(t, eng, gap_s)
	durs = [b - a for a, b in bouts]
	rests = [bouts[i + 1][0] - bouts[i][1] for i in range(len(bouts) - 1)]
	return {
		"engaged_frac": float(eng.mean()) if len(eng) else 0.0,
		"bout_s": pct(durs, (10, 50, 90)),
		"rest_s": pct(rests, (10, 50, 90)),
		"bouts": len(bouts),
	}


def _bouts(t, flag, gap_s: float) -> list[tuple[float, float]]:
	out: list[tuple[float, float]] = []
	idx = np.nonzero(flag)[0]
	if idx.size == 0:
		return out
	a = b = t[idx[0]]
	for i in idx[1:]:
		if t[i] - b > gap_s:
			out.append((a, b))
			a = t[i]
		b = t[i]
	out.append((a, b))
	return [(a, b) for a, b in out if b - a > 0.2]


def toward_toy(k: Kin, toy_x, toy_y, max_deg: float = 60.0):
	bearing = np.arctan2(toy_y - k.y, toy_x - k.x)
	head = np.arctan2(k.vy, k.vx)
	return np.degrees(np.abs(np.angle(np.exp(1j * (bearing - head))))) < max_deg


def gantry_response(t, cmd_v, enc_v, max_lag_s: float = 0.3) -> dict:
	"""Commanded vs encoder speed on one axis. Why: the toy's real accel and lag."""
	t = np.asarray(t, float)
	ok = np.isfinite(cmd_v) & np.isfinite(enc_v)
	if ok.sum() < 50:
		return {"n": int(ok.sum())}
	g = np.arange(t[ok][0], t[ok][-1], 0.002)
	c = np.interp(g, t[ok], np.asarray(cmd_v)[ok])
	e = np.interp(g, t[ok], np.asarray(enc_v)[ok])
	lags = np.arange(0, int(max_lag_s / 0.002))
	err = [float(np.mean(np.abs(c[: len(c) - L] - e[L:]))) for L in lags]
	acc = np.abs(np.diff(e)) / 0.002
	return {
		"lag_s": float(lags[int(np.argmin(err))] * 0.002),
		"accel_mm_s2": pct(acc, (90, 99)),
		"max_speed_mm_s": float(np.max(np.abs(e))),
	}
