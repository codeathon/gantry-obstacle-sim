"""How ferret-like the Sphero stimulus was: per behaviour, the ferret's number (profile), what
was commanded after the Sphero's caps, and what the camera saw it achieve."""

from __future__ import annotations

import math
from collections import defaultdict

from prey_eval.series import frames, pct, running, speeds

ACCEL_WINDOW_S = 0.1  # Why: speed differences over ~100 ms; shorter is centroid noise


def _key(r: dict) -> str:
	m, p = r.get("sph_mode") or "?", r.get("sph_phase") or ""
	return m if p in ("", m) else f"{m}:{p}"


def _accels(sp: list[tuple[float, float, str]]) -> list[tuple[str, float]]:
	"""(behaviour, speed change / time) over ~ACCEL_WINDOW_S, attributed to its start."""
	out, j = [], 0
	for t, v, key in sp:
		while j < len(sp) and sp[j][0] < t + ACCEL_WINDOW_S:
			j += 1
		if j < len(sp) and sp[j][0] - t < 2 * ACCEL_WINDOW_S:
			out.append((key, (sp[j][1] - v) / (sp[j][0] - t)))
	return out


def fidelity_metrics(rows: list[dict], meta: dict) -> dict:
	fr = frames(running(rows))
	groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
	sp = []
	for t, vx, vy, i in speeds(fr, k=5):
		r = fr[i]
		v = math.hypot(vx, vy)
		sp.append((t, v, _key(r)))
		g = groups[_key(r)]
		g["achieved"].append(v)
		g["want"].append(r.get("sph_want_mm_s") or 0.0)
		g["cmd"].append(r.get("sph_cmd_mm_s") or 0.0)
	for k, a in _accels(sp):
		groups[k]["accel"].append(a)
	out = {k: _group(g) for k, g in sorted(groups.items())}
	return {"by_behaviour": out, "caps_static": meta.get("static_caps", []),
		"caps_runtime": meta.get("cap_log", []), "safety_limits": meta.get("limits", {}),
		"ble_ack_ms": pct([(b - a) * 1e3 for a, b in meta.get("acks", [])])}


def _group(g: dict) -> dict:
	n = len(g["achieved"])
	mean = lambda v: sum(v) / len(v) if v else 0.0  # noqa: E731
	ach, want, cmd = mean(g["achieved"]), mean(g["want"]), mean(g["cmd"])
	acc = sorted(a for a in g["accel"] if a > 0)
	return {"samples": n, "ferret_mm_s": round(want, 1), "commanded_mm_s": round(cmd, 1),
		"achieved_mm_s": round(ach, 1), "achieved_p90_mm_s": pct(g["achieved"])["p90"],
		"achieved_vs_ferret": round(ach / want, 3) if want > 1 else None,
		"achieved_vs_commanded": round(ach / cmd, 3) if cmd > 1 else None,
		"accel_p90_mm_s2": pct(acc)["p90"]}
