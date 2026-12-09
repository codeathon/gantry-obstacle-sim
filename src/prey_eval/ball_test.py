"""Ball test (--ball-test): no ferret. The Sphero drives a planned route while the camera
tracks it; the route and the ball's real path are drawn on the video and on a map.

Route (route()): inset ROUTE_MARGIN_MM from the soft walls, A→B→C→D→A, the diagonals
A→C and D→B (via C→D), then B→L→R across the middle, R→M (centre) and M→A — one lap at
each of LAP_SPEEDS (capped below the ball's top speed), stopping STOP_S at every corner. Before the laps the ball sits still STILL_S (tracking
jitter) and drives to A (not scored).

Steering: pure pursuit on the camera track — aim at a point LOOKAHEAD ahead along the
segment (further ahead the faster, for the ~0.35 s lag), slow down so the ball can stop
at the corner, stop within ARRIVE_MM.

Scores (ball_test in summary.json): detection share; jitter of the still ball (tracking
precision); per leg the commanded vs measured speed, heading error, start delay and
stopping time; cross-track error (distance from the route) per lap; stop error at each
corner. Errors are the ball's control error plus the tracker's (jitter says how much of
the latter there is).
"""

from __future__ import annotations

import math
from collections import deque

ROUTE_MARGIN_MM = 150.0
LAP_SPEEDS = (150.0, 300.0, 450.0)
STILL_S, STOP_S = 3.0, 0.8
ARRIVE_MM = 40.0
LOOKAHEAD_MM = 80.0
# Why 100: the rig's Mini barely moves from rest at 60 mm/s (≈ 33 drive units; its
# calibration has 49 mm/s at 30 units), so a 60 mm/s creep stalled it short of the corner.
CREEP_MM_S = 100.0
LEG_TIMEOUT_EXTRA_S = 4.0
# Speed runs: one corner-to-corner run per drive level across the whole soft-wall box.
# Why: the calibration square's legs are too short for the top levels (rig, 8 Dec 2026:
# 150 and 200 units ran out of floor and were dropped, capping the ball at 348 mm/s).
SPEED_RUN_LEVELS = (100, 150, 200, 255)
SPEED_RUN_MARGIN_MM = 90.0
TRAIL_S = 4.0


def route(walls) -> list[tuple[str, tuple[float, float]]]:
	"""Outer rectangle, both diagonals, a sweep across the middle, the centre, back to A
	(~6.4 m a lap on the rig's floor): straight legs of every length and direction, and
	turns from 45° to 180°."""
	x0, y0, x1, y1 = walls
	m = ROUTE_MARGIN_MM
	a, b, c, d = (x0 + m, y0 + m), (x1 - m, y0 + m), (x1 - m, y1 - m), (x0 + m, y1 - m)
	ym, xm = (y0 + y1) / 2, (x0 + x1) / 2
	return [("A", a), ("B", b), ("C", c), ("D", d), ("A", a), ("C", c), ("D", d), ("B", b),
		("L", (x0 + m, ym)), ("R", (x1 - m, ym)), ("M", (xm, ym)), ("A", a)]


def _vel_of(s) -> tuple[float, float]:
	from prey_eval.prey_session import _vel

	return _vel(s._ball_hist) if s.ball_now is not None else (0.0, 0.0)


def _proj(p, a, b) -> tuple[float, float, float]:
	"""(distance along a→b, length, distance from the segment) of point p."""
	dx, dy = b[0] - a[0], b[1] - a[1]
	L = math.hypot(dx, dy) or 1.0
	u = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (L * L)))
	q = (a[0] + u * dx, a[1] + u * dy)
	return u * L, L, math.hypot(p[0] - q[0], p[1] - q[1])


class BallTest:
	def __init__(self, session) -> None:
		self.s = session
		self.route = route(session.walls)
		self.legs: list[dict] = []
		self.trail: deque = deque()

	def run(self) -> dict:
		s = self.s
		top = 0.9 * s.caps.max_speed_mm_s
		s.video_lines = [[s.rig.pipeline.mm_to_px(*p) for _, p in self.route]] + (s.video_lines or [])
		s.video_trail = self.trail
		self._hold(STILL_S, "still", record_as="still")
		self.speed_runs = self._speed_runs()
		top = 0.9 * s.caps.max_speed_mm_s
		self._go(None, self.route[0], min(200.0, top), "approach", -1)
		for lap, v in enumerate(LAP_SPEEDS):
			v = min(v, top)
			for k in range(1, len(self.route)):
				self._go(self.route[k - 1], self.route[k], v, f"lap{lap + 1} {self.route[k - 1][0]}-{self.route[k][0]}", lap + 1)
		s.event("ball_test", "end")
		return {"route": [(n, [round(c, 1) for c in p]) for n, p in self.route], "legs": self.legs,
			"speed_runs": self.speed_runs}

	# ---- speed runs

	def _speed_runs(self) -> list[dict]:
		s = self.s
		x0, y0, x1, y1 = s.walls
		m = SPEED_RUN_MARGIN_MM
		# Why the diagonal away from the keep-out: the magnet corner is a corner of the box.
		ends = max([[(x0 + m, y0 + m), (x1 - m, y1 - m)], [(x0 + m, y1 - m), (x1 - m, y0 + m)]],
			key=lambda e: min(s.keep_out.gap(p) for p in e) if s.keep_out else 0.0)
		out = []
		for k, units in enumerate(SPEED_RUN_LEVELS):
			a, b = ends[k % 2], ends[(k + 1) % 2]
			self._go(None, ("start", a), 200.0, f"speed run {units} to start", -2)
			out.append(self._run_level(units, a, b))
			self._hold(STOP_S, f"speed run {units} stop")
		self._apply_speed_runs(out)
		return out

	def _run_level(self, units: int, a, b) -> dict:
		"""Fixed drive level a→b, steered on the camera; brake in time for the far end."""
		s = self.s
		name = f"speed run {units}"
		s.video_note = f"  {name} units"
		s.event("ball_test", "speed_run", units=units)
		lag, acc = s.p.lag_s, max(s.caps.max_accel_mm_s2, 200.0)
		speeds, end = [], s.rig.now() + 6.0
		while s.rig.now() < end:
			tk = self._tick(name)
			if not tk.new_frame or tk.me is None:
				continue
			vx, vy = _vel_of(s)
			v = math.hypot(vx, vy)
			left = math.hypot(b[0] - tk.me[0], b[1] - tk.me[1])
			if left < v * lag + v * v / (2 * acc) + 40.0:
				break
			speeds.append(v)
			s.cmd.observe(tk.t, vx, vy, lag)
			course = math.degrees(math.atan2(b[1] - tk.me[1], b[0] - tk.me[0]))
			if s.cmd.last is None or s.cmd.last.units != units or abs((course - s.cmd.last.course_deg + 180) % 360 - 180) > 3:
				if s.keep_out is not None:
					course, _ = s.keep_out.filter(tk.me, course, 1.0)
				s.cmd.drive_units(tk.t, course, units)
				s._stopped, s._cmd_mm_s = False, 1.0
		s._stop(s.rig.now())
		top = sorted(speeds)[int(0.9 * (len(speeds) - 1))] if speeds else None
		# Why the top tenth: the run is mostly acceleration; the last stretch is nearest steady.
		plateau = [v for v in speeds[-max(1, len(speeds) // 4):]]
		flat = bool(plateau) and top is not None and min(plateau) > 0.85 * top
		return {"units": units, "mm_s": round(top, 1) if top else None, "steady": flat, "samples": len(speeds)}

	def _apply_speed_runs(self, runs: list[dict]) -> None:
		"""Merge the measured levels into the calibration (save with --calibrate)."""
		from dataclasses import replace

		from sphero.calibration import _rising, save_calibration

		s = self.s
		got = {r["units"]: r["mm_s"] for r in runs if r["mm_s"]}
		if not got:
			return
		table = {u: v for u, v in s.cal.speed_table if u < min(got)}
		table.update(got)
		new = _rising(sorted(table.items()))
		s.cal = replace(s.cal, speed_table=new, max_speed_mm_s=max(v for _, v in new))
		s.cmd.cal = s.cal
		s.caps = replace(s.caps, max_speed_mm_s=s.cal.max_speed_mm_s)
		s.event("ball_test", "speed_table", table=[(u, round(v, 1)) for u, v in new])
		if s.o.full_calibration and not s.rig.dry_run:
			save_calibration(s.cal, s.o.cal_path)

	# ---- driving

	def _tick(self, phase: str):
		s = self.s
		tk = s.tick()
		if tk.new_frame:
			s._record(tk, None, None)
			s.res.rows[-1].update(phase=phase, cmd_mm_s=round(s._cmd_mm_s, 1), cmd_course=round(s._course, 1))
			if tk.me is not None:
				self.trail.append((tk.t, s.rig.pipeline.mm_to_px(*tk.me)))
			while self.trail and self.trail[0][0] < tk.t - TRAIL_S:
				self.trail.popleft()
		return tk

	def _hold(self, secs: float, note: str, record_as: str = "stop") -> None:
		s = self.s
		s.video_note = "  " + note
		s._stop(s.rig.now())
		end = s.rig.now() + secs
		while s.rig.now() < end:
			self._tick(record_as)

	def _go(self, start, goal, v: float, name: str, lap: int) -> None:
		"""Drive from start (None: wherever the ball is) to goal along the straight line."""
		s = self.s
		a = start[1] if start else (s._me or goal[1])
		b = goal[1]
		leg = {"name": name, "lap": lap, "v_cmd": round(v, 1), "t0": round(s.rig.now() - s.t0, 3)}
		s.video_note = f"  {name}  cmd {v:.0f} mm/s"
		s.event("ball_test", "leg_start", leg=name, v_cmd=round(v, 1))
		timeout = s.rig.now() + math.hypot(b[0] - a[0], b[1] - a[1]) / max(v, 50.0) * 2.0 + LEG_TIMEOUT_EXTRA_S
		leg["result"] = self._steer(a, b, v, timeout, name)
		s._stop(s.rig.now())
		leg["t_stop"] = round(s.rig.now() - s.t0, 3)
		self._hold(STOP_S, f"{name}  stop", record_as="stop")
		leg["rest_error_mm"] = round(math.hypot(s._me[0] - b[0], s._me[1] - b[1]), 1) if s._me else None
		self.legs.append(leg)

	def _steer(self, a, b, v: float, timeout: float, name: str) -> str:
		s = self.s
		lag, acc = s.p.lag_s, max(s.caps.max_accel_mm_s2, 200.0)
		while s.rig.now() < timeout:
			tk = self._tick(name)
			if not tk.new_frame:
				continue
			if tk.me is None:
				s._stop(tk.t)
				continue
			s.cmd.observe(tk.t, *_vel_of(s), lag)
			along, L, _ = _proj(tk.me, a, b)
			left = math.hypot(b[0] - tk.me[0], b[1] - tk.me[1])
			if left < ARRIVE_MM or along >= L - 1.0:
				return "arrived"
			ahead = min(L, along + LOOKAHEAD_MM + v * lag)
			u = ahead / L
			tx, ty = a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])
			course = math.degrees(math.atan2(ty - tk.me[1], tx - tk.me[0]))
			# Why less the lag at the MEASURED speed: the ball keeps rolling for lag s after a
			# slow-down is sent. Using the commanded speed (first rig run, 8 Dec 2026) left no
			# room inside ~150 mm at 427 mm/s, the command fell to the floor speed, and the ball
			# stopped 5–7 cm short of 8 of 11 corners and waited out the timeout.
			vm = math.hypot(*_vel_of(s))
			room = max(0.0, left - vm * lag)
			s._drive(tk.t, course, max(CREEP_MM_S, min(v, math.sqrt(2 * 0.6 * acc * room))))
		return "timeout"


# --------------------------------------------------------------------------- scoring

def ball_test_metrics(rows: list[dict], test: dict) -> dict:
	frames = [r for r in rows if r.get("new_frame") and r.get("phase")]
	if not frames:
		return {}
	seen = [r for r in frames if r.get("ball_valid")]
	route_pts = [tuple(p) for _, p in test["route"]]
	return {"detection_share": round(len(seen) / len(frames), 4), "longest_gap_s": _longest_gap(frames),
		"still_jitter_mm": _jitter([r for r in seen if r["phase"] == "still"]),
		"legs": [_leg(l, frames) for l in test["legs"]],
		"laps": _laps(seen, route_pts, test["legs"])}


def _longest_gap(frames: list[dict]) -> float:
	best, start = 0.0, None
	for r in frames:
		if not r.get("ball_valid"):
			start = r["t_s"] if start is None else start
		elif start is not None:
			best, start = max(best, r["t_s"] - start), None
	return round(best, 3)


def _jitter(rs: list[dict]) -> dict | None:
	if len(rs) < 10:
		return None
	xs, ys = [r["ball_x"] for r in rs], [r["ball_y"] for r in rs]
	mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
	d = sorted(math.hypot(x - mx, y - my) for x, y in zip(xs, ys))
	sd = lambda v, m: math.sqrt(sum((a - m) ** 2 for a in v) / len(v))  # noqa: E731
	return {"sd_x": round(sd(xs, mx), 2), "sd_y": round(sd(ys, my), 2), "p95_radius": round(d[int(0.95 * (len(d) - 1))], 2)}


def _speed(r: dict) -> float:
	return math.hypot(r.get("ball_vx") or 0.0, r.get("ball_vy") or 0.0)


def _leg(leg: dict, frames: list[dict]) -> dict:
	t0, t1 = leg["t0"], leg["t_stop"]
	run = [r for r in frames if t0 <= r["t_s"] <= t1 and r.get("ball_valid")]
	after = [r for r in frames if t1 < r["t_s"] <= t1 + STOP_S and r.get("ball_valid")]
	moving = [r for r in run if _speed(r) > max(40.0, 0.3 * leg["v_cmd"])]
	onset = round(moving[0]["t_s"] - t0, 3) if moving else None
	steady = [r for r in run if onset is not None and r["t_s"] >= t0 + onset + 0.5 and r["t_s"] <= t1 - 0.3]
	sp = sorted(_speed(r) for r in steady)
	err = [abs((math.degrees(math.atan2(r["ball_vy"], r["ball_vx"])) - r["cmd_course"] + 180) % 360 - 180)
		for r in steady if r.get("cmd_course") not in (None, "") and _speed(r) > 30]
	still = next((r for r in after if _speed(r) < 30.0), None)
	return dict(leg, v_measured=round(sp[len(sp) // 2], 1) if sp else None,
		heading_error_deg=round(sorted(err)[len(err) // 2], 1) if err else None, start_delay_s=onset,
		stop_time_s=round(still["t_s"] - t1, 3) if still else None, frames=len(run))


def _laps(seen: list[dict], pts, legs: list[dict]) -> list[dict]:
	out = []
	for lap in sorted({l["lap"] for l in legs if l["lap"] > 0}):
		ls = [l for l in legs if l["lap"] == lap]
		rs = [r for r in seen if any(l["t0"] <= r["t_s"] <= l["t_stop"] for l in ls)]
		xt = sorted(min(_proj((r["ball_x"], r["ball_y"]), a, b)[2] for a, b in zip(pts, pts[1:])) for r in rs)
		rest = [l["rest_error_mm"] for l in ls if l.get("rest_error_mm") is not None]
		out.append({"lap": lap, "v_cmd": ls[0]["v_cmd"], "arrived": sum(l["result"] == "arrived" for l in ls),
			"legs": len(ls), "cross_track_median_mm": round(xt[len(xt) // 2], 1) if xt else None,
			"cross_track_p95_mm": round(xt[int(0.95 * (len(xt) - 1))], 1) if xt else None,
			"cross_track_max_mm": round(xt[-1], 1) if xt else None,
			"corner_error_median_mm": round(sorted(rest)[len(rest) // 2], 1) if rest else None,
			"corner_error_max_mm": round(max(rest), 1) if rest else None})
	return out


def save_map(path, frame, route_px, track_px_by_lap, arrive_px: float = 45.0) -> bool:
	"""PNG: the last camera frame, the planned route (blue, corners named) and the ball's
	tracked path per lap (green, yellow, magenta)."""
	try:
		import cv2
		import numpy as np
	except ImportError:
		return False
	img = cv2.cvtColor(np.frombuffer(frame.pixels, np.uint8).reshape(frame.height_px, frame.width_px), cv2.COLOR_GRAY2BGR)
	colours = [(0, 200, 0), (0, 220, 255), (255, 0, 255), (255, 255, 0)]
	for k, pts in enumerate(track_px_by_lap):
		if len(pts) > 1:
			cv2.polylines(img, [np.int32(pts)], False, colours[k % len(colours)], 2)
	cv2.polylines(img, [np.int32([p for _, p in route_px])], False, (255, 80, 0), 2)
	fs = img.shape[1] / 1400.0  # Why: text sized to the frame (rig 1280 px, dry run 640)
	for name, p in route_px:
		cv2.circle(img, (int(p[0]), int(p[1])), int(arrive_px), (255, 80, 0), 1)
		cv2.putText(img, name, (int(p[0]) + 8, int(p[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * fs, (255, 80, 0), 2)
	cv2.putText(img, "route (blue, circles = corner target); ball path: lap 1 green, 2 yellow, 3 magenta",
		(int(20 * fs), int(40 * fs)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * fs, (255, 255, 255), max(1, int(2 * fs)))
	return bool(cv2.imwrite(str(path), img))
