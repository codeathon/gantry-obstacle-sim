#!/usr/bin/env python3
"""Closed-loop latency test: camera frame → OpenCV finds the toy → Zaber command → toy moves.

Measures, per trial and summarised (p50 / p90 / max):

	capture_ms      exposure start (camera clock) → frame in host memory
	detect_ms       OpenCV toy detection on that frame
	cmd_rtt_ms      move_velocity sent → X-MCC acknowledged
	to_encoder_ms   command sent → encoder reports motion   (separate trials, see --encoder-trials)
	to_seen_ms      command sent → first frame (host receive) where the toy has moved
	loop_ms         exposure start of the frame we decided on → exposure start of the first
	                frame that shows the toy moving ("glass to glass" for the whole loop)

Also reports the camera's real frame interval and dropped frames.

Needs: pypylon, opencv-python(-headless), numpy, zaber-motion. The toy must be in view of
the camera and on a clear patch of floor. The tested axis (--axis y or x) moves at most
~100 mm per trial.

	python3 tools/loop_latency_test.py --port /dev/ttyACM0                 # auto-picks the fastest camera
	python3 tools/loop_latency_test.py --port /dev/ttyACM0 --serial 4052... --trials 50
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


# ==========================================================================
# camera
# ==========================================================================

def open_camera(serial: str | None, exposure_us: float, gain_db: float, fps: float):
	from pypylon import pylon

	tl = pylon.TlFactory.GetInstance()
	devs = tl.EnumerateDevices()
	if not devs:
		sys.exit("no Basler camera found")
	cams = []
	for d in devs:
		if serial and d.GetSerialNumber() != serial:
			continue
		cams.append(d)
	if not cams:
		sys.exit(f"camera {serial} not found; have {[d.GetSerialNumber() for d in devs]}")
	# Why: without --serial pick the camera that can run fastest (the '200 Hz' one).
	best, best_fps = None, -1.0
	for d in cams:
		try:
			cam = pylon.InstantCamera(tl.CreateDevice(d))
			cam.Open()
		except Exception as e:
			# Why: a mocap recording or pylon Viewer may hold a camera; skip it, don't crash.
			print(f"  skip {d.GetModelName()} {d.GetSerialNumber()}: {str(e).splitlines()[0][:90]}")
			continue
		_configure(cam, exposure_us, gain_db, fps)
		f = _get(cam, "ResultingFrameRate", 0.0)
		if f > best_fps:
			if best is not None:
				best.Close()
			best, best_fps = cam, f
		else:
			cam.Close()
	if best is None:
		sys.exit("no camera could be opened — close pylon Viewer / other recordings, or pass --serial")
	print(f"camera {_get(best, 'DeviceModelName', '?')} serial {_get(best, 'DeviceSerialNumber', '?')}: "
		f"{_get(best, 'Width', 0)}x{_get(best, 'Height', 0)} Mono8, exposure {_get(best, 'ExposureTime', 0):.0f} us, "
		f"gain {_get(best, 'Gain', 0):.1f} dB, {best_fps:.1f} fps")
	return best


def _configure(cam, exposure_us: float, gain_db: float, fps: float) -> None:
	for name, value in (("PixelFormat", "Mono8"), ("ExposureAuto", "Off"), ("GainAuto", "Off"),
			("ExposureTime", exposure_us), ("Gain", gain_db), ("AcquisitionFrameRateEnable", True)):
		_set(cam, name, value)
	# Why: ask for the target fps; the camera clamps to what exposure + link allow.
	node = getattr(cam, "AcquisitionFrameRate", None)
	if node is not None:
		try:
			node.SetValue(min(fps, node.GetMax()))
		except Exception:
			pass
	cam.MaxNumBuffer.SetValue(16)


def _set(cam, name: str, value) -> None:
	try:
		getattr(cam, name).SetValue(value)
	except Exception:
		pass


def _get(cam, name: str, default):
	try:
		return getattr(cam, name).GetValue()
	except Exception:
		return default


class ClockSync:
	"""camera tick (ns) → host perf_counter seconds.

	Why: capture latency = host receive − exposure start, and the exposure start is
	only known on the camera's clock. TimestampLatch samples it between two host reads.
	"""

	def __init__(self, cam) -> None:
		self.offset_s = None
		best = None
		for _ in range(20):
			try:
				h0 = time.perf_counter()
				cam.TimestampLatch.Execute()
				h1 = time.perf_counter()
				tick = cam.TimestampLatchValue.GetValue()
			except Exception:
				return
			span = h1 - h0
			if best is None or span < best[0]:
				best = (span, (h0 + h1) / 2 - tick * 1e-9)
		self.offset_s = best[1]
		self.uncertainty_ms = best[0] * 1e3 / 2

	def to_host(self, tick: int) -> float | None:
		return None if self.offset_s is None else tick * 1e-9 + self.offset_s


def grab(cam, timeout_ms: int = 1000):
	"""Newest frame: (pixels, camera_tick, host_receive_s, frame_id)."""
	from pypylon import pylon

	r = cam.RetrieveResult(timeout_ms, pylon.TimeoutHandling_ThrowException)
	host = time.perf_counter()
	try:
		if not r.GrabSucceeded():
			return None
		return r.Array.copy(), int(r.TimeStamp), host, int(r.BlockID)
	finally:
		r.Release()


# ==========================================================================
# toy detection
# ==========================================================================

class ToyDetector:
	"""Background without the toy (median of frames with the toy in different places), then
	|frame − background| → largest blob = toy. Why: works for any toy colour/floor."""

	def __init__(self, bg: np.ndarray, thr: int, min_area: int, scale: float) -> None:
		self.scale = scale
		self.bg = self._small(bg).astype(np.int16)
		self.thr = thr
		self.min_area = min_area * scale * scale
		self.k = np.ones((3, 3), np.uint8)

	def _small(self, img: np.ndarray) -> np.ndarray:
		if self.scale == 1.0:
			return img
		return cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

	def find(self, img: np.ndarray) -> tuple[float, float] | None:
		d = cv2.absdiff(self._small(img).astype(np.int16), self.bg).astype(np.uint8)
		m = cv2.morphologyEx((d > self.thr).astype(np.uint8), cv2.MORPH_OPEN, self.k)
		n, _, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
		if n <= 1:
			return None
		j = 1 + int(np.argmax(st[1:, 4]))
		if st[j, 4] < self.min_area:
			return None
		return float(ce[j][0] / self.scale), float(ce[j][1] / self.scale)


class MarkerDetector(ToyDetector):
	"""Marker on the toy brighter (or darker) than every floor pixel → threshold → largest
	blob. Why: on the striped floor the toy's contrast with the background flips stripe to
	stripe, so |frame − bg| snaps the centroid by one stripe pitch; a marker outside the
	floor's grey range does not care which stripe it is on."""

	def __init__(self, bg: np.ndarray, level: int, min_area: int, scale: float, bright: bool = True) -> None:
		super().__init__(bg, 0, min_area, scale)
		self.level = int(level)
		self.bright = bright

	def find(self, img: np.ndarray) -> tuple[float, float] | None:
		s = self._small(img)
		m = ((s > self.level) if self.bright else (s < self.level)).astype(np.uint8)
		m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k)
		n, _, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
		if n <= 1:
			return None
		j = 1 + int(np.argmax(st[1:, 4]))
		if st[j, 4] < self.min_area:
			return None
		return float(ce[j][0] / self.scale), float(ce[j][1] / self.scale)


MARKER_MIN_MARGIN = 12  # grey levels between the marker and the nearest floor pixel


def calibrate_marker(bg: np.ndarray, img: np.ndarray, args) -> tuple[MarkerDetector, dict]:
	"""Measure the toy's marker in this run's frame and set the threshold between it and the
	floor. Why: the toy's tape/card changes between sessions; a fixed level would silently
	start tracking stripes or lose the marker."""
	coarse = ToyDetector(bg, args.thr, args.min_area_px, 1.0)
	d = cv2.absdiff(img.astype(np.int16), coarse.bg).astype(np.uint8)
	n, lab, st, _ = cv2.connectedComponentsWithStats((d > args.thr).astype(np.uint8), connectivity=8)
	if n <= 1:
		sys.exit("toy not visible against the background at the start position — see *.bg.png")
	j = 1 + int(np.argmax(st[1:, 4]))
	toy_px = img[lab == j].astype(float)
	# Why: compare with the floor the toy will cross (its rows, inner 80 % of columns),
	# not the dark walls and frame at the image edges.
	y0, h, w = st[j, 1], st[j, 3], img.shape[1]
	band = bg[max(0, y0 - 2 * h): y0 + 3 * h, w // 10: w - w // 10]
	floor_hi, floor_lo = np.percentile(band, 99.99), np.percentile(band, 0.01)
	mark_hi, mark_lo = np.percentile(toy_px, 90), np.percentile(toy_px, 10)
	bright = (mark_hi - floor_hi) >= (floor_lo - mark_lo)
	margin = (mark_hi - floor_hi) if bright else (floor_lo - mark_lo)
	if args.marker_level:
		level = args.marker_level
	elif margin < MARKER_MIN_MARGIN:
		sys.exit(f"marker too close to the floor (margin {margin:.0f} grey levels, need {MARKER_MIN_MARGIN}): "
			f"floor {floor_lo:.0f}–{floor_hi:.0f}, toy {mark_lo:.0f}–{mark_hi:.0f}. Use brighter (retroreflective) "
			"or blacker (matte) tape, or force --marker-level.")
	else:
		level = (floor_hi + mark_hi) / 2 if bright else (floor_lo + mark_lo) / 2
	area = int(((img > level) if bright else (img < level)).sum())
	# Why: a small tape patch can be under the toy-blob minimum; keep a third of what was seen.
	det = MarkerDetector(bg, int(round(level)), min(args.min_area_px, max(20, area // 3)), args.scale, bright)
	return det, {"polarity": "bright" if bright else "dark", "level": int(round(level)),
		"margin_grey": round(float(margin), 1), "floor_grey": [round(float(floor_lo)), round(float(floor_hi))],
		"toy_grey_p10_p90": [round(float(mark_lo)), round(float(mark_hi))], "marker_area_px": area,
		"toy_area_px": int(toy_px.size)}


# ==========================================================================
# gantry
# ==========================================================================

class Toy:
	"""Moves one gantry axis with zaber-motion: Y (single motor) or X (lockstep pair);
	the other axis stays put."""

	def __init__(self, port: str, axis: str = "y") -> None:
		from zaber_motion import Units
		from zaber_motion.ascii import Connection

		self.U = Units
		self.conn = Connection.open_serial_port(port)
		devs = self.conn.detect_devices()
		print("zaber chain:", ", ".join(f"{d.name} ({d.axis_count} axes)" for d in devs))
		# Why: an X-JOY3 joystick (0 axes) can sit first on the daisy chain.
		self.dev = next((d for d in devs if d.axis_count > 0), None)
		if self.dev is None:
			sys.exit("no Zaber controller with axes on this port")
		x_axes, ls = self._lockstep()
		y_num = next(i for i in range(1, self.dev.axis_count + 1) if i not in x_axes)
		if axis == "x":
			if not x_axes:
				sys.exit("--axis x: no enabled lockstep group 1 on this controller")
			# Why: X is two motors in lockstep; move the group, read settings off its first axis.
			self.ax, primary, self.name = ls, self.dev.get_axis(x_axes[0]), f"X (lockstep axes {x_axes})"
		else:
			self.ax = primary = self.dev.get_axis(y_num)
			self.name = f"Y (axis {y_num})"
		self.axis_label = axis.upper()
		# Why: read the encoder off a motor; lockstep groups do not all expose a position.
		self.primary = primary
		self._read_settings(primary, [self.dev.get_axis(a) for a in (x_axes if axis == "x" else [y_num])])
		print(f"zaber {self.dev.name}: moving {self.name}, travel {self.lo:.0f}-{self.hi:.0f} mm, "
			f"stored accel {self.accel:.0f} mm/s², maxspeed {self.maxspeed:.0f} mm/s")

	def _lockstep(self):
		try:
			ls = self.dev.get_lockstep(1)
			if ls.is_enabled():
				return list(ls.get_axis_numbers()), ls
		except Exception:
			pass
		return [], None

	def _read_settings(self, primary, motors) -> None:
		U = self.U
		L = U.LENGTH_MILLIMETRES
		self.lo = primary.settings.get("limit.min", L)
		self.hi = primary.settings.get("limit.max", L)
		self.accel = primary.settings.get("accel", U.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED)
		self.maxspeed = primary.settings.get("maxspeed", U.VELOCITY_MILLIMETRES_PER_SECOND)
		# Why: a previous stall (FS) leaves a fault flag that blocks or confuses the next move.
		for m in motors:
			try:
				flags = m.warnings.clear_flags()
				if flags:
					print(f"cleared axis {m.axis_number} warning flags: {sorted(flags)}")
			except Exception:
				pass

	def pos(self) -> float:
		return self.primary.get_position(self.U.LENGTH_MILLIMETRES)

	def goto(self, mm: float, speed: float = 300.0, accel: float = 1000.0) -> None:
		# Why: stored defaults (2.6 m/s) stalled Y on the rig; positioning is not what we test.
		U = self.U
		self.ax.move_absolute(mm, U.LENGTH_MILLIMETRES, wait_until_idle=True,
			velocity=speed, velocity_unit=U.VELOCITY_MILLIMETRES_PER_SECOND,
			acceleration=accel, acceleration_unit=U.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED)

	def velocity(self, mm_s: float) -> tuple[float, float]:
		"""Returns (sent_s, acked_s). move_velocity returns when the X-MCC replies."""
		t0 = time.perf_counter()
		self.ax.move_velocity(mm_s, self.U.VELOCITY_MILLIMETRES_PER_SECOND)
		return t0, time.perf_counter()

	def stop(self) -> None:
		self.ax.stop(wait_until_idle=True)

	def close(self) -> None:
		try:
			self.ax.stop()
		finally:
			self.conn.close()


# ==========================================================================
# test
# ==========================================================================

def build_background(cam, toy: Toy, centre: float, spread_mm: float) -> np.ndarray:
	"""Median of frames with the toy at 5 Y positions → floor without the toy."""
	frames = []
	for k in (-2, -1, 0, 1, 2):
		toy.goto(centre + k * spread_mm / 2)
		time.sleep(0.15)
		for _ in range(3):
			grab(cam)  # flush stale buffers
		f = grab(cam)
		if f is not None:
			frames.append(f[0])
	toy.goto(centre)
	return np.median(np.stack(frames), axis=0).astype(np.uint8)


def camera_stats(cam, sync: ClockSync, n: int = 400) -> dict:
	ticks, caps, ids = [], [], []
	for _ in range(n):
		f = grab(cam)
		if f is None:
			continue
		_, tick, host, bid = f
		ticks.append(tick)
		ids.append(bid)
		h = sync.to_host(tick)
		if h is not None:
			caps.append((host - h) * 1e3)
	dt = np.diff(np.array(ticks, float)) * 1e-6
	drops = int(np.sum(np.diff(ids) > 1))
	return {"frame_interval_ms": _pct(dt), "fps_measured": round(1000.0 / float(np.median(dt)), 1),
		"dropped_frames": drops, "of_frames": len(ids), "capture_ms": _pct(caps)}


def one_trial(cam, det: ToyDetector, toy: Toy, sync: ClockSync, speed: float, move_px: float,
		trace_s: float = 0.0, confirm: int = 2) -> dict | None:
	f = None
	for _ in range(3):
		f = grab(cam)  # Why: decide on a fresh frame, not one buffered before the trial.
	if f is None:
		return None
	img, tick0, host0, _ = f
	t_det0 = time.perf_counter()
	p0 = det.find(img)
	t_det1 = time.perf_counter()
	if p0 is None:
		return {"error": "toy not found"}
	sent, acked = toy.velocity(speed)
	seen, trace, run_ = None, [], []
	while time.perf_counter() - sent < 1.0:
		g = grab(cam)
		if g is None:
			continue
		p = det.find(g[0])
		h = sync.to_host(g[1])
		if p is not None:
			# Why: per-frame displacement vs time since command shows whether the visible
			# toy lags the carriage (string/arm compliance) or detection is slow.
			trace.append(((h if h is not None else g[2]) - sent, float(np.hypot(p[0] - p0[0], p[1] - p0[1]))))
		# Why: one frame past the threshold can be a blob flicker; require confirm frames in a
		# row and date the motion to the first of them.
		run_ = run_ + [g] if (p is not None and trace[-1][1] > move_px) else []
		if seen is None and len(run_) >= confirm:
			seen = run_[0]
		if seen is not None and time.perf_counter() - sent > trace_s:
			break
	toy.stop()
	h0 = sync.to_host(tick0)
	out = {"capture_ms": (host0 - h0) * 1e3 if h0 is not None else None,
		"detect_ms": (t_det1 - t_det0) * 1e3, "cmd_rtt_ms": (acked - sent) * 1e3,
		"decide_ms": (sent - host0) * 1e3}
	if seen is None:
		out["error"] = "motion not seen within 1 s"
		return out
	out["to_seen_ms"] = (seen[2] - sent) * 1e3
	out["loop_ms"] = (seen[1] - tick0) * 1e-6
	out["_trace"] = trace
	return out


def encoder_trial(toy: Toy, speed: float, move_mm: float = 0.2) -> float | None:
	p0 = toy.pos()
	sent, _ = toy.velocity(speed)
	while time.perf_counter() - sent < 1.0:
		if abs(toy.pos() - p0) > move_mm:
			t = time.perf_counter()
			toy.stop()
			return (t - sent) * 1e3
	toy.stop()
	return None


def run(args) -> dict:
	cam = open_camera(args.serial, args.exposure_us, args.gain_db, args.fps)
	from pypylon import pylon

	sync = ClockSync(cam)
	cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
	toy = Toy(args.port, args.axis)
	try:
		centre = (toy.lo + toy.hi) / 2
		print("building background (toy visits 5 positions)…")
		bg = build_background(cam, toy, centre, args.bg_spread_mm)
		cv2.imwrite(str(Path(args.out).with_suffix(".bg.png")), bg)
		f = grab(cam)
		if f is None:
			sys.exit("no camera frame")
		det, marker = _detector(bg, f[0], args)
		if det.find(f[0]) is None:
			sys.exit("toy not detected at the start position — check lighting/--thr/--min-area-px; see *.bg.png")
		_save_check(f[0], det, Path(args.out).with_suffix(".check.png"))
		px_per_mm = _px_per_mm(cam, det, toy, centre)
		print("camera stats…")
		cstats = camera_stats(cam, sync)
		t_det = []
		for _ in range(100):
			t0 = time.perf_counter()
			det.find(f[0])
			t_det.append((time.perf_counter() - t0) * 1e3)
		trials = _trials(cam, det, toy, sync, args, centre)
		enc = _encoder_trials(toy, args, centre)
	finally:
		toy.close()
		cam.StopGrabbing()
		cam.Close()
	return _report(args, sync, cstats, t_det, trials, enc, toy, px_per_mm, marker)


def _detector(bg: np.ndarray, img: np.ndarray, args):
	if not args.marker:
		return ToyDetector(bg, args.thr, args.min_area_px, args.scale), None
	det, marker = calibrate_marker(bg, img, args)
	print(f"marker mode: {marker['polarity']} marker, threshold {marker['level']}, "
		f"margin {marker['margin_grey']} grey levels over the floor")
	return det, marker


def _marker_mm(marker: dict | None, px_per_mm) -> dict | None:
	# Why: the toy's footprint sets how big a disc the ferret detector must ignore.
	if not marker or not px_per_mm:
		return marker
	area_mm2 = marker["toy_area_px"] / px_per_mm ** 2
	return {**marker, "toy_diameter_mm": round(float(2 * np.sqrt(area_mm2 / np.pi)), 1)}


def _trials(cam, det, toy, sync, args, centre) -> list[dict]:
	rows = []
	for k in range(args.trials):
		sign = 1.0 if k % 2 == 0 else -1.0
		toy.goto(centre - sign * 40)
		time.sleep(args.settle_s)
		r = one_trial(cam, det, toy, sync, sign * args.speed, args.move_px, args.trace_s, args.confirm_frames) or {"error": "no frame"}
		r["trial"] = k
		rows.append(r)
		msg = r.get("error") or f"loop {r['loop_ms']:.1f} ms, cmd->seen {r['to_seen_ms']:.1f} ms"
		print(f"  trial {k + 1}/{args.trials}: {msg}")
	toy.goto(centre)
	return rows


def _encoder_trials(toy, args, centre) -> list[float]:
	out = []
	for k in range(args.encoder_trials):
		sign = 1.0 if k % 2 == 0 else -1.0
		toy.goto(centre - sign * 40)
		time.sleep(args.settle_s)
		v = encoder_trial(toy, sign * args.speed)
		if v is not None:
			out.append(v)
	toy.goto(centre)
	return out


def _px_per_mm(cam, det, toy, centre: float, span: float = 100.0) -> float | None:
	"""Image scale along the tested axis from two known toy positions. Why: converts the 'moved' pixel
	threshold to mm so the acceleration build-up can be taken out of the delay."""
	pts = []
	for y in (centre - span / 2, centre + span / 2):
		toy.goto(y)
		time.sleep(0.2)
		for _ in range(3):
			g = grab(cam)
		pts.append(det.find(g[0]) if g is not None else None)
	toy.goto(centre)
	if None in pts:
		return None
	return float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) / span)


def _buildup_ms(dist_mm: float, accel: float) -> float:
	# Why: from rest the toy needs sqrt(2d/a) to cover d — motion, not latency.
	return float(np.sqrt(2.0 * dist_mm / accel) * 1e3) if accel and accel > 0 else 0.0


def _report(args, sync, cstats, t_det, trials, enc, toy, px_per_mm, marker=None) -> dict:
	ok = [t for t in trials if "error" not in t]
	col = lambda k: [t[k] for t in ok if t.get(k) is not None]
	seen_mm = args.move_px / px_per_mm if px_per_mm else None
	b_seen = _buildup_ms(seen_mm, toy.accel) if seen_mm else 0.0
	b_enc = _buildup_ms(0.2, toy.accel)
	rep = {
		"gantry": {"axis": toy.axis_label, "moved": toy.name, "stored_accel_mm_s2": round(toy.accel, 1), "stored_maxspeed_mm_s": round(toy.maxspeed, 1),
			"px_per_mm": round(px_per_mm, 3) if px_per_mm else None, "moved_threshold_mm": round(seen_mm, 2) if seen_mm else None,
			"accel_buildup_ms_camera": round(b_seen, 1), "accel_buildup_ms_encoder": round(b_enc, 1)},
		"camera": cstats,
		"marker": _marker_mm(marker, px_per_mm),
		"clock_sync_uncertainty_ms": getattr(sync, "uncertainty_ms", None),
		"detect_ms_static_frame": _pct(t_det),
		"trials_ok": len(ok), "trials_failed": len(trials) - len(ok),
		"capture_ms": _pct(col("capture_ms")),
		"detect_ms": _pct(col("detect_ms")),
		"decide_ms (frame received -> command sent)": _pct(col("decide_ms")),
		"cmd_rtt_ms": _pct(col("cmd_rtt_ms")),
		"cmd_to_encoder_motion_ms": _pct(enc),
		"cmd_to_encoder_motion_ms_minus_buildup": _pct([v - b_enc for v in enc]),
		"cmd_to_motion_seen_ms": _pct(col("to_seen_ms")),
		"cmd_to_motion_seen_ms_minus_buildup": _pct([v - b_seen for v in col("to_seen_ms")]),
		"loop_ms (exposure of decided frame -> exposure of first moved frame)": _pct(col("loop_ms")),
		"loop_ms_minus_buildup": _pct([v - b_seen for v in col("loop_ms")]),
		"settings": {k: v for k, v in vars(args).items()},
	}
	out = Path(args.out)
	_write_trace(out.with_suffix(".trace.csv"), trials, px_per_mm)
	trials = [{k: v for k, v in t.items() if k != "_trace"} for t in trials]
	out.with_suffix(".json").write_text(json.dumps(rep, indent=2, default=str))
	with open(out.with_suffix(".csv"), "w", newline="") as fh:
		keys = sorted({k for t in trials for k in t})
		w = csv.DictWriter(fh, keys)
		w.writeheader()
		w.writerows(trials)
	return rep


def _write_trace(path: Path, trials: list[dict], px_per_mm) -> None:
	"""trial, ms since command (exposure time of the frame), toy displacement px and mm."""
	with open(path, "w", newline="") as fh:
		w = csv.writer(fh)
		w.writerow(["trial", "t_ms_since_cmd", "disp_px", "disp_mm"])
		for t in trials:
			for ts, d in t.get("_trace", []):
				w.writerow([t["trial"], f"{ts * 1e3:.2f}", f"{d:.2f}", f"{d / px_per_mm:.2f}" if px_per_mm else ""])


def _save_check(img, det: ToyDetector, path: Path) -> None:
	p = det.find(img)
	vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
	if p is not None:
		cv2.circle(vis, (int(p[0]), int(p[1])), 25, (0, 0, 255), 3)
	cv2.imwrite(str(path), vis)


def _pct(xs) -> dict:
	a = np.asarray([x for x in xs if x is not None], float)
	if a.size == 0:
		return {"n": 0}
	return {"p50": round(float(np.percentile(a, 50)), 2), "p90": round(float(np.percentile(a, 90)), 2),
		"max": round(float(a.max()), 2), "min": round(float(a.min()), 2), "n": int(a.size)}


def main(argv=None) -> None:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--port", default="/dev/ttyACM0")
	p.add_argument("--serial", help="camera serial; default = fastest connected camera")
	p.add_argument("--fps", type=float, default=200.0)
	p.add_argument("--exposure-us", type=float, default=2000.0)
	p.add_argument("--gain-db", type=float, default=6.0)
	p.add_argument("--trials", type=int, default=40)
	p.add_argument("--encoder-trials", type=int, default=20)
	p.add_argument("--axis", choices=["y", "x"], default="y", help="gantry axis to move (x = lockstep pair)")
	p.add_argument("--speed", type=float, default=200.0, help="axis velocity mm/s during a trial")
	p.add_argument("--move-px", type=float, default=2.0, help="toy centroid shift that counts as 'moved'")
	p.add_argument("--thr", type=int, default=30, help="|frame - background| threshold")
	p.add_argument("--marker", action="store_true", help="track a marker on the toy (bright or dark, measured each run) instead of background difference")
	p.add_argument("--marker-level", type=int, default=None, help="force the marker threshold (default: measured each run between the floor and the toy)")
	p.add_argument("--confirm-frames", type=int, default=2, help="frames in a row past --move-px before motion counts as seen")
	p.add_argument("--min-area-px", type=int, default=300)
	p.add_argument("--scale", type=float, default=0.5, help="detect on a downscaled frame (speed)")
	p.add_argument("--bg-spread-mm", type=float, default=200.0)
	p.add_argument("--settle-s", type=float, default=0.3)
	p.add_argument("--trace-s", type=float, default=0.3, help="keep recording toy displacement this long after the command")
	p.add_argument("--out", default="loop_latency")
	rep = run(p.parse_args(argv))
	print(json.dumps({k: v for k, v in rep.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
	main()
