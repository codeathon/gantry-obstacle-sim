"""How fast the prey toy answers a ferret behaviour change.

For each lunge / approach onset the emulator commanded at t_cmd:

	t_seen   first camera frame where the Sphero's closing speed toward the toy rises
	         (baseline over the 0.3 s before + max(80 mm/s, 30 % of the commanded rise))
	t_react  first chase decision after t_seen that changes mode, or whose commanded
	         velocity gains ≥ 100 mm/s away from the Sphero
	t_toy    first encoder reading after t_react that moves toward the new command

Reported: sphero_lag = t_seen − t_cmd (the stimulus' own BLE + motor + camera delay, not the
toy's), seen_to_command, command_to_toy and seen_to_toy (the toy's response), p50/p90.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from prey_eval.series import at_or_before, frames, median, pct, running, speeds

KINDS = ("lunge_start", "approach_start")


@dataclass(frozen=True)
class ResponseParams:
	baseline_s: float = 0.3
	min_rise_mm_s: float = 80.0
	rise_frac: float = 0.3
	seen_window_s: float = 1.5
	react_window_s: float = 1.0
	react_dv_mm_s: float = 100.0
	toy_window_s: float = 0.5
	toy_dv_mm_s: float = 30.0


def closing_series(rows: list[dict]) -> list[tuple[float, float]]:
	"""(t, ball speed toward the toy, arena mm/s, from the test's own tracker)."""
	fr = frames(running(rows))
	out = []
	for t, vx, vy, i in speeds(fr):
		r = fr[i]
		dx, dy = r["toy_x"] - r["ball_x"], r["toy_y"] - r["ball_y"]
		n = math.hypot(dx, dy) or 1.0
		out.append((t, (vx * dx + vy * dy) / n))
	return out


def onset(closing, t_cmd: float, cmd_mm_s: float, p: ResponseParams) -> float | None:
	base = median([c for t, c in closing if t_cmd - p.baseline_s <= t <= t_cmd]) or 0.0
	thr = base + max(p.min_rise_mm_s, p.rise_frac * (cmd_mm_s - max(base, 0.0)))
	return next((t for t, c in closing if t_cmd <= t <= t_cmd + p.seen_window_s and c >= thr), None)


def _away(r: dict) -> tuple[float, float]:
	"""Unit vector Sphero → toy (rail); zero when the Sphero was not tracked in that row."""
	if r.get("ball_rail_x") is None or not r.get("ball_valid"):
		return 0.0, 0.0
	dx, dy = r["toy_rail_x"] - r["ball_rail_x"], r["toy_rail_y"] - r["ball_rail_y"]
	n = math.hypot(dx, dy) or 1.0
	return dx / n, dy / n


def reaction(run: list[dict], times: list[float], t_seen: float, p: ResponseParams) -> float | None:
	i = at_or_before(times, t_seen)
	if i < 0:
		return None
	b = run[i]
	ux, uy = _away(b)
	for r in run[i + 1:]:
		if r["t_s"] > t_seen + p.react_window_s:
			return None
		gain = (r["cmd_vx"] - b["cmd_vx"]) * ux + (r["cmd_vy"] - b["cmd_vy"]) * uy
		if r["reason"] != b["reason"] or gain >= p.react_dv_mm_s:
			return r["t_s"]
	return None


def toy_moves(run: list[dict], times: list[float], t_react: float, p: ResponseParams) -> float | None:
	i = at_or_before(times, t_react)
	b = run[i]
	v0 = (b["toy_rail_vx"], b["toy_rail_vy"])
	ex, ey = b["cmd_vx"] - v0[0], b["cmd_vy"] - v0[1]
	need = math.hypot(ex, ey)
	if need < 20.0:
		return None  # Why: the reaction changed mode but asked for no new motion
	ux, uy = ex / need, ey / need
	for r in run[i + 1:]:
		if r["t_s"] > t_react + p.toy_window_s:
			return None
		if (r["toy_rail_vx"] - v0[0]) * ux + (r["toy_rail_vy"] - v0[1]) * uy >= min(p.toy_dv_mm_s, 0.5 * need):
			return r["t_s"]
	return None


def response_metrics(rows: list[dict], events: list[tuple], p: ResponseParams | None = None) -> dict:
	p = p or ResponseParams()
	run = running(rows)
	times = [r["t_s"] for r in run]
	closing = closing_series(rows)
	per = []
	for t, src, kind, d in events:
		if src != "emulator" or kind not in KINDS or not run or t < times[0]:
			continue
		per.append(_one(run, times, closing, t, kind, d, p))
	out = {k: _summary([e for e in per if e["kind"] == k]) for k in KINDS}
	out["all"] = _summary(per)
	out["events"] = per
	return out


def _one(run, times, closing, t_cmd, kind, d, p) -> dict:
	e = {"kind": kind, "mode": d.get("mode"), "t_cmd": round(t_cmd, 4), "seen": None, "react": None, "toy": None}
	ts = onset(closing, t_cmd, float(d.get("cmd_mm_s") or 0.0), p)
	tr = reaction(run, times, ts, p) if ts is not None else None
	tt = toy_moves(run, times, tr, p) if tr is not None else None
	e.update(seen=ts, react=tr, toy=tt)
	return e


def _summary(ev: list[dict]) -> dict:
	def d(a, b):
		return [e[b] - e[a] for e in ev if e[a] is not None and e[b] is not None]
	return {
		"n": len(ev),
		"not_seen": sum(e["seen"] is None for e in ev),
		"no_reaction": sum(e["seen"] is not None and e["react"] is None for e in ev),
		"no_toy_motion": sum(e["react"] is not None and e["toy"] is None for e in ev),
		"sphero_lag_s": pct(d("t_cmd", "seen")),
		"seen_to_command_s": pct(d("seen", "react")),
		"command_to_toy_s": pct(d("react", "toy")),
		"seen_to_toy_s": pct(d("seen", "toy")),
	}
