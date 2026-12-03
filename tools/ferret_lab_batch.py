#!/usr/bin/env python3
"""Batch ferret + toy tracking for the lab's 5-camera mocap recordings.

Reads the recording sheet (CSV/TSV export), finds each session's synchronized
videos, tracks the ferret (dark blob) and toy (bright blob) in the overhead
cameras, maps them to floor millimetres, fuses the cameras, and writes:

	<out>/<record_name>/tracks.csv.gz   per frame: t_s, ferret x/y mm, toy x/y mm, validity
	<out>/<record_name>/summary.json    speeds, accel, time budget, toy/chase metrics, sheet metadata
	<out>/<record_name>/qa.jpg          floor outline + track on a frame — glance at it
	<out>/all_sessions.csv              one row per session (from `summarize`)
	<out>/profiles_by_age.json          per age band numbers for the chase software

Needs only python3, numpy, opencv-python (pip install numpy opencv-python-headless).

	# 1. once: check the floor calibration on a good session (writes calib/ + qa image)
	python3 ferret_lab_batch.py calibrate --sheet sheet.tsv --out results \\
		--session ferret_757_EyeCameras_P41_E13
	# 2. everything (resumable; finished sessions are skipped)
	python3 ferret_lab_batch.py run --sheet sheet.tsv --out results --workers 4
	# 3. tables + age profiles
	python3 ferret_lab_batch.py summarize --out results

If the data is not at the sheet's recording_path, add --search-root /data/folder
(any folder whose name contains the record_name is used) or
--path-map /home/scholl-lab=/mnt/lab.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import sys
import time
import traceback
import warnings
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

# Why: all-NaN slices (ferret out of view) are expected; keep the log readable.
warnings.filterwarnings("ignore", category=RuntimeWarning)

# --- calibration defaults -------------------------------------------------
# Why: picked by hand on ferret_757 P41 (2025-07-09) camera 25000609, full-res px,
# order = arena (0,0) (W,0) (W,W) (0,W). Each session re-aligns them to its own
# background (ECC), so a camera that moved a little is followed automatically.
REF_CAM = "25000609"
REF_CORNERS = [[238, 298], [793, 288], [935, 925], [95, 930]]
OVERHEAD_CAMS = ["25000609", "25006505"]
SCALE = 0.5            # track at half resolution (1024 → 512)
FPS_FALLBACK = 90.0

# --- tracking thresholds (half-res px) ------------------------------------
DARK_THR = 45          # background − frame, ferret is dark
BRIGHT_THR = 70        # frame − background, toy is white
MIN_FERRET_PX = 150
MIN_TOY_PX = 40
AGREE_MM = 40.0        # cameras must agree this well for a frame to count
JUMP_MM = 45.0         # > 4 m/s between frames at 90 fps = tracking jump


# ==========================================================================
# sheet + file discovery
# ==========================================================================

def read_sheet(path: Path) -> list[dict]:
	text = path.read_text(encoding="utf-8-sig", errors="replace")
	delim = "\t" if text.count("\t") > text.count(",") else ","
	rows = list(csv.reader(text.splitlines(), delimiter=delim))
	head_i = next(i for i, r in enumerate(rows) if any(c.strip().lower() == "record_name" for c in r))
	head = [h.strip().lower() for h in rows[head_i]]
	out = []
	for r in rows[head_i + 1:]:
		d = {h: (r[i].strip() if i < len(r) else "") for i, h in enumerate(head) if h}
		if d.get("record_name"):
			out.append(d)
	return out


def build_index(roots: list[Path]) -> dict[str, list[Path]]:
	"""Folder name → paths, a few levels deep. Why: data rarely sits at the sheet path."""
	idx: dict[str, list[Path]] = {}
	for root in roots:
		base_depth = len(root.parts)
		for dirpath, dirnames, _ in os.walk(root):
			if len(Path(dirpath).parts) - base_depth >= 4:
				dirnames[:] = []
			for d in dirnames:
				idx.setdefault(d, []).append(Path(dirpath) / d)
	return idx


def locate_session(row: dict, path_map: list[tuple[str, str]], index: dict) -> Path | None:
	p = row.get("recording_path", "")
	for old, new in path_map:
		if p.startswith(old):
			p = new + p[len(old):]
	name = row["record_name"]
	cands = ([Path(p)] if p and Path(p).is_dir() else []) + sorted(
		(q for k, qs in index.items() if name in k for q in qs),
		# Why: prefer exact-name folders over e.g. "<name>__1" re-takes.
		key=lambda q: (not q.name.endswith(name), len(q.name)))
	# Why two passes: the sheet path often holds only raw videos while a synced
	# copy exists elsewhere; synced wins so reruns never switch source.
	for want_raw in (False, True):
		for q in cands:
			v = _videos(q)
			if v and all(x["raw"] == want_raw for x in v.values()):
				return q
	return None


def _videos(folder: Path) -> dict[str, dict]:
	"""serial → {video, ts, row, raw}. Synchronized videos if present, else raw_videos/.

	Why raw: sessions never run through the lab's sync step (all of 410/831) only
	have raw_videos/<serial>.mp4 + one timestamps.npy (cameras × frames) and an
	index→serial map. Cameras are then aligned by timestamp, not frame number.
	"""
	out = {}
	for mp4 in folder.rglob("*_synchronized_corrected.mp4"):
		serial = mp4.name.split("_")[0]
		ts = mp4.with_name(f"{serial}_synchronized_timestamps_utc.npy")
		out[serial] = {"video": mp4, "ts": ts if ts.exists() else None, "row": None, "raw": False}
	if out:
		return out
	for mapping in folder.rglob("index_to_serial_number_mapping.json"):
		ts = mapping.parent / "timestamps.npy"
		try:
			idx = json.loads(mapping.read_text())
		except (OSError, ValueError):
			continue
		for row, serial in idx.items():
			mp4 = mapping.parent / f"{serial}.mp4"
			if mp4.exists():
				out[str(serial)] = {"video": mp4, "ts": ts if ts.exists() else None, "row": int(row), "raw": True}
	return out


# ==========================================================================
# per-camera tracking
# ==========================================================================

def _gray_small(frame) -> np.ndarray:
	g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
	return cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


def background(video: Path, n_frames: int, samples: int = 80) -> np.ndarray:
	"""Floor without the animal. Why: masked median — a ferret resting for half
	the session would otherwise be baked into the floor and vanish."""
	cap = cv2.VideoCapture(str(video))
	stack = []
	for i in np.linspace(0, n_frames - 1, samples).astype(int):
		cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
		ok, f = cap.read()
		if ok:
			stack.append(_gray_small(f))
	st = np.stack(stack).astype(np.float32)
	bg = np.median(st, 0)
	fg = np.abs(st - bg) > 25
	k = np.ones((15, 15), np.uint8)
	fg = np.stack([cv2.dilate(m.astype(np.uint8), k) > 0 for m in fg])
	st[fg] = np.nan
	with np.errstate(all="ignore"):
		clean = np.nanmedian(st, 0)
	return np.where(np.isfinite(clean), clean, bg).astype(np.float32)


def _largest(mask: np.ndarray, min_px: int):
	n, lab, st, ce = cv2.connectedComponentsWithStats(mask, 8)
	if n <= 1:
		return None
	j = 1 + int(np.argmax(st[1:, 4]))
	if st[j, 4] < min_px:
		return None
	return j, lab, st[j], ce[j]


def track_camera(video: Path, cache: Path) -> dict:
	"""Per frame (full-res px): ferret centroid/area/length, toy centroid/area."""
	if cache.exists():
		z = np.load(cache)
		return {k: z[k] for k in z.files}
	cap = cv2.VideoCapture(str(video))
	n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
	bg = background(video, n)
	cols = {k: np.full(n, np.nan, np.float32) for k in ("fx", "fy", "farea", "flen", "tx", "ty", "tarea")}
	k_open = np.ones((3, 3), np.uint8)
	# Why: floor stripes run vertically in these views; a wide close bridges the
	# black stripes that cut a dark ferret into slices.
	k_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
	for i in range(n):
		ok, f = cap.read()
		if not ok:
			break
		g = _gray_small(f).astype(np.float32)
		_ferret(cols, i, bg - g, k_open, k_bridge)
		_toy(cols, i, g - bg, k_open)
	cols["bg"] = bg
	np.savez_compressed(cache, **cols)
	return cols


def _ferret(cols, i, dark_diff, k_open, k_bridge) -> None:
	m = (dark_diff > DARK_THR).astype(np.uint8)
	m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
	m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_bridge)
	m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
	hit = _largest(m, MIN_FERRET_PX)
	if hit is None:
		return
	j, lab, st, ce = hit
	ys, xs = np.nonzero(lab[st[1]:st[1] + st[3], st[0]:st[0] + st[2]] == j)
	(_, _), (a, b), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
	cols["fx"][i], cols["fy"][i] = ce[0] / SCALE, ce[1] / SCALE
	cols["farea"][i] = st[4] / SCALE ** 2
	cols["flen"][i] = max(a, b) / SCALE


def _toy(cols, i, bright_diff, k_open) -> None:
	m = cv2.morphologyEx((bright_diff > BRIGHT_THR).astype(np.uint8), cv2.MORPH_OPEN, k_open)
	hit = _largest(m, MIN_TOY_PX)
	if hit is None:
		return
	_, _, st, ce = hit
	cols["tx"][i], cols["ty"][i] = ce[0] / SCALE, ce[1] / SCALE
	cols["tarea"][i] = st[4] / SCALE ** 2


# ==========================================================================
# floor calibration
# ==========================================================================

def arena_square(arena_mm: float) -> np.ndarray:
	return np.float32([[0, 0], [arena_mm, 0], [arena_mm, arena_mm], [0, arena_mm]])


def load_calib(out: Path) -> list[dict]:
	"""All calibration entries (one per rig setup). Why: the rig changed between
	2025-07, 2025-10 and 2026; each session uses whichever entry its view matches."""
	f = out / "calib" / "calib.json"
	if not f.exists():
		return [{"ref_cam": REF_CAM, "corners": REF_CORNERS, "bg": None, "from_session": "default"}]
	data = json.loads(f.read_text())
	entries = data["entries"] if "entries" in data else [data]
	for e in entries:
		e["bg"] = cv2.imread(str(out / "calib" / e["bg_file"]), cv2.IMREAD_GRAYSCALE)
	return entries


def best_calib(entries: list[dict], bg_now: np.ndarray) -> tuple[np.ndarray, float, str]:
	best = (np.float32(entries[0]["corners"]), float("nan"), entries[0].get("from_session", ""))
	for e in entries:
		corners, cc = align_corners(e, bg_now)
		if not np.isfinite(best[1]) or (np.isfinite(cc) and cc > best[1]):
			best = (corners, cc, e.get("from_session", ""))
	return best


def align_corners(calib: dict, bg_now: np.ndarray) -> tuple[np.ndarray, float]:
	"""Move the calibrated corners onto this session's view of the floor.

	Why: cameras get bumped between sessions ('camera 505 crooked'). ECC on the
	background (stripes, checkerboards) finds the image-to-image homography.
	Returns corners (full-res px) and the ECC correlation (≥0.8 is trustworthy).
	"""
	corners = np.float32(calib["corners"])
	if calib.get("bg") is None:
		return corners, float("nan")
	a = cv2.GaussianBlur(calib["bg"].astype(np.float32), (5, 5), 0)
	b = cv2.GaussianBlur(bg_now.astype(np.float32), (5, 5), 0)
	warp = np.eye(3, dtype=np.float32)
	crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
	try:
		cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
	except cv2.error:
		return corners, 0.0
	half = corners * SCALE
	moved = cv2.perspectiveTransform(half[None], warp)[0] / SCALE
	return moved.astype(np.float32), float(cc)


def to_mm(H: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
	p = np.stack([x, y], 1).astype(np.float64)
	out = np.full_like(p, np.nan)
	ok = np.isfinite(p).all(1)
	if ok.any():
		out[ok] = cv2.perspectiveTransform(p[ok][None], H)[0]
	return out


def fit_other_cam(ref_mm: np.ndarray, cam: dict) -> tuple[np.ndarray | None, float]:
	"""Homography for a non-reference camera from ferret positions both cameras saw.

	Why: no per-camera clicking — the ferret is the calibration target. Residual
	(median mm) tells whether this camera actually sees the floor from above.
	"""
	px = np.stack([cam["fx"], cam["fy"]], 1)
	ok = np.isfinite(px).all(1) & np.isfinite(ref_mm).all(1)
	if ok.sum() < 500:
		return None, float("nan")
	H, inl = cv2.findHomography(px[ok].astype(np.float32), ref_mm[ok].astype(np.float32), cv2.RANSAC, 30.0)
	if H is None:
		return None, float("nan")
	res = np.linalg.norm(to_mm(H, cam["fx"], cam["fy"])[ok] - ref_mm[ok], axis=1)
	return H, float(np.median(res))


# ==========================================================================
# fusion + kinematics
# ==========================================================================

def fuse(points: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Average cameras that agree. Returns xy, n_agreeing, max disagreement."""
	P = np.stack(points)                       # cams × n × 2
	med = np.nanmedian(P, 0)
	d = np.linalg.norm(P - med[None], axis=2)  # cams × n
	use = np.isfinite(d) & (d < AGREE_MM / 2 + 1e-9)
	with np.errstate(all="ignore"):
		xy = np.nansum(np.where(use[..., None], P, 0), 0) / use.sum(0)[:, None]
		dis = np.nanmax(np.where(np.isfinite(d), d, np.nan), 0) * 2
	return xy, use.sum(0), dis


def valid_mask(xy: np.ndarray, n_ok: np.ndarray, need: int, pad: int = 2) -> np.ndarray:
	step = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1)]
	ok = (n_ok >= need) & np.isfinite(xy).all(1) & ~(step > JUMP_MM)
	bad = ~ok
	for s in range(1, pad + 1):
		bad = bad | np.r_[bad[s:], [True] * s] | np.r_[[True] * s, bad[:-s]]
	return ~bad


def sg(t, x, y, ok, window_s: float = 0.11, order: int = 3):
	"""Savitzky–Golay x, v, a per valid run. Why: 1 px jitter → huge raw accel."""
	dt = float(np.median(np.diff(t)))
	half = max(order // 2 + 1, int(round(window_s / dt / 2)))
	xs = np.arange(-half, half + 1, dtype=float)
	pinv = np.linalg.pinv(np.vander(xs, order + 1, increasing=True))
	kern = [pinv[0], pinv[1] / dt, 2 * pinv[2] / dt ** 2]
	out = [np.full(len(t), np.nan) for _ in range(6)]
	for a, b in _runs(ok):
		if b - a < 2 * half + 1:
			continue
		for src, base in ((x, 0), (y, 3)):
			for d, k in enumerate(kern):
				out[base + d][a + half:b - half] = np.convolve(src[a:b], k[::-1], mode="valid")
	return out  # x, vx, ax, y, vy, ay


def _runs(ok: np.ndarray) -> list[tuple[int, int]]:
	edges = np.diff(np.r_[0, ok.astype(int), 0])
	return list(zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]))


# ==========================================================================
# metrics
# ==========================================================================

def pct(a, qs=(50, 90, 95, 99)) -> dict:
	a = np.asarray(a, float)
	a = a[np.isfinite(a)]
	if a.size == 0:
		return {"n": 0}
	d = {f"p{q}": round(float(np.percentile(a, q)), 1) for q in qs}
	d.update(max=round(float(a.max()), 1), n=int(a.size))
	return d


def rise_accel(t, speed, lo: float = 150.0, hi: float = 500.0) -> list[float]:
	"""Mean accel of each walk→run transition (lo→hi mm/s). Why: needs only velocity,
	so it survives the position noise that swamps second-derivative percentiles."""
	out, i, n = [], 0, len(speed)
	while i < n:
		if not (np.isfinite(speed[i]) and speed[i] < lo):
			i += 1
			continue
		j = i
		while j < n and np.isfinite(speed[j]) and speed[j] < hi and j - i < int(1.0 / (t[1] - t[0])):
			j += 1
		if j < n and np.isfinite(speed[j]) and speed[j] >= hi:
			s = j
			while s > i and speed[s] >= lo:
				s -= 1
			if t[j] > t[s]:
				out.append((hi - lo) / (t[j] - t[s]))
			i = j + int(0.3 / (t[1] - t[0]))
		else:
			i = j + 1
	return out


def bursts(t, speed, dist, toward, lo: float = 100.0, hi: float = 500.0) -> list[dict]:
	out, i, n = [], 0, len(speed)
	while i < n:
		if not (np.isfinite(speed[i]) and speed[i] < lo):
			i += 1
			continue
		j = i
		while j < n and np.isfinite(speed[j]) and speed[j] < hi:
			j += 1
		if j >= n or not np.isfinite(speed[j]):
			i = j + 1
			continue
		s = j
		while s > i and speed[s] >= lo:
			s -= 1
		e = j
		while e < n and np.isfinite(speed[e]) and speed[e] >= lo:
			e += 1
		out.append({"t": float(t[s]), "peak_speed": float(np.nanmax(speed[s:e])),
			"dist_at_onset": float(dist[s]) if np.isfinite(dist[s]) else None,
			"toward_toy": bool(toward[min(s + 3, e - 1)])})
		i = e
	return out


def engagement(t, speed, dist, toward, engage_mm: float = 500.0, gap_s: float = 0.5) -> dict:
	eng = np.isfinite(dist) & (dist < engage_mm) & (((speed > 150) & toward) | (dist < 150))
	idx = np.nonzero(eng)[0]
	bouts = []
	if idx.size:
		a = b = t[idx[0]]
		for k in idx[1:]:
			if t[k] - b > gap_s:
				bouts.append((a, b))
				a = t[k]
			b = t[k]
		bouts.append((a, b))
	bouts = [(a, b) for a, b in bouts if b - a > 0.2]
	minutes = (t[-1] - t[0]) / 60.0
	return {"engaged_frac": round(float(eng.mean()), 4), "bouts_per_min": round(len(bouts) / minutes, 2),
		"bout_s": pct([b - a for a, b in bouts], (50, 90)),
		"rest_s": pct([bouts[i + 1][0] - bouts[i][1] for i in range(len(bouts) - 1)], (50, 90))}


def contacts(t, dist, contact_mm: float = 120.0) -> dict:
	near = np.isfinite(dist) & (dist < contact_mm)
	starts = np.nonzero(near & ~np.r_[False, near[:-1]])[0]
	before = []
	for s in starts:
		w = (t >= t[s] - 0.3) & (t < t[s] - 0.05) & np.isfinite(dist)
		if w.any():
			before.append(float(np.nanmin(dist[w])))
	minutes = (t[-1] - t[0]) / 60.0
	return {"count": int(len(starts)), "per_min": round(len(starts) / minutes, 2),
		"dist_150ms_before_mm": pct(before, (10, 50, 90))}


def session_metrics(t, f_xy, f_ok, toy_xy, toy_ok, noise_xy) -> dict:
	x, vx, ax, y, vy, ay = sg(t, f_xy[:, 0], f_xy[:, 1], f_ok)
	sp = np.hypot(vx, vy)
	s = np.where(np.isfinite(sp), sp, np.nan)
	at = (vx * ax + vy * ay) / np.maximum(sp, 1e-6)
	nx = sg(t, noise_xy[:, 0], noise_xy[:, 1], f_ok)
	noise_sp, noise_acc = np.hypot(nx[1], nx[4]), np.hypot(nx[2], nx[5])
	dist = np.where(toy_ok & f_ok, np.hypot(toy_xy[:, 0] - x, toy_xy[:, 1] - y), np.nan)
	bearing = np.arctan2(toy_xy[:, 1] - y, toy_xy[:, 0] - x)
	toward = np.degrees(np.abs(np.angle(np.exp(1j * (bearing - np.arctan2(vy, vx)))))) < 60
	fin = s[np.isfinite(s)]
	bs = bursts(t, s, dist, toward)
	lunges = [b["dist_at_onset"] for b in bs if b["toward_toy"] and b["dist_at_onset"] is not None]
	return {
		"valid_frac": round(float(f_ok.mean()), 4),
		"speed_mm_s": pct(s),
		"time_budget": {k: round(float(v), 4) for k, v in {
			"still_lt30": np.mean(fin < 30), "slow_30_150": np.mean((fin >= 30) & (fin < 150)),
			"moving_150_500": np.mean((fin >= 150) & (fin < 500)), "running_ge500": np.mean(fin >= 500)}.items()},
		"rise_accel_150_500_mm_s2": pct(rise_accel(t, s), (10, 50, 90)),
		"accel_p99_mm_s2": pct(np.where(at > 0, at, np.nan), (95, 99)),
		"noise": {"speed_p50": round(float(np.nanmedian(noise_sp)), 1), "accel_p99": round(float(np.nanpercentile(noise_acc, 99)), 0)},
		"bursts_per_min": round(len(bs) / ((t[-1] - t[0]) / 60), 2),
		"burst_peak_speed_mm_s": pct([b["peak_speed"] for b in bs], (50, 90)),
		"toy_valid_frac": round(float(toy_ok.mean()), 4),
		"ferret_toy_dist_mm": pct(dist, (10, 50, 90)),
		"lunge_onset_dist_mm": pct(lunges, (10, 50, 90)),
		"engagement": engagement(t, s, dist, toward),
		"contacts": contacts(t, dist),
		"_series": (t, x, y, s, dist),
	}


# ==========================================================================
# one session
# ==========================================================================

def process_session(job: dict) -> dict:
	row, folder, out_dir, arena_mm, cams_wanted = job["row"], Path(job["folder"]), Path(job["out_dir"]), job["arena_mm"], job["cams"]
	out_dir.mkdir(parents=True, exist_ok=True)
	t0 = time.time()
	vids = _videos(folder)
	cams = [c for c in vids if (cams_wanted == ["all"] or c in cams_wanted) and _readable(vids[c]["video"])]
	calibs = load_calib(Path(job["out_root"]))
	if job.get("calib_from"):
		# Why: when two rigs both match poorly, ECC can pick the wrong one; the operator knows.
		calibs = [e for e in calibs if e.get("from_session") == job["calib_from"]] or calibs
	ref = calibs[0]["ref_cam"]
	if ref not in cams:
		return _fail(out_dir, row, f"reference camera {ref} video missing/unreadable; have {sorted(vids)}")
	tag = lambda c: "_raw" if vids[c]["raw"] else ""
	tracks = {c: track_camera(vids[c]["video"], out_dir / f"cam_{c}{tag(c)}.npz") for c in cams}
	t_abs = {c: cam_seconds(vids[c], len(tracks[c]["fx"])) for c in cams}
	t_ref = t_abs[ref]
	n = len(t_ref)
	tracks = {c: (tracks[c] if c == ref else align_to_ref(tracks[c], t_abs[c], t_ref)) for c in cams}
	corners, ecc, calib_from = best_calib(calibs, tracks[ref]["bg"])
	H_ref = cv2.getPerspectiveTransform(corners, arena_square(arena_mm))
	ref_f = to_mm(H_ref, tracks[ref]["fx"], tracks[ref]["fy"])
	Hs, fits = {ref: H_ref}, {ref: 0.0}
	for c in cams:
		if c != ref:
			H, res = fit_other_cam(ref_f, tracks[c])
			fits[c] = res
			# Why: a side-view camera fits badly; it would only add error.
			if H is not None and res < 25.0:
				Hs[c] = H
	t = _fill_times(t_ref)
	result = _fuse_and_measure(row, t - t[0], tracks, Hs, n, out_dir)
	result["video_source"] = "raw" if vids[ref]["raw"] else "synchronized"
	result.update(cams_used=sorted(Hs), cam_fit_residual_mm={c: _r(v) for c, v in fits.items()},
		ecc=_r(ecc, 3), calib_from=calib_from, corners_px=np.round(corners, 1).tolist(), seconds=round(time.time() - t0, 1))
	_qa_image(vids[ref]["video"], corners, result.pop("_series"), out_dir / "qa.jpg", H_ref)
	(out_dir / "summary.json").write_text(json.dumps(result, indent=2, default=_json))
	return {"record_name": row["record_name"], "ok": True, "seconds": result["seconds"]}


def _fuse_and_measure(row, t, tracks, Hs, n, out_dir) -> dict:
	cams = sorted(Hs)
	fer = [to_mm(Hs[c], tracks[c]["fx"], tracks[c]["fy"]) for c in cams]
	toy = [to_mm(Hs[c], tracks[c]["tx"], tracks[c]["ty"]) for c in cams]
	f_xy, f_n, f_dis = fuse(fer)
	need = 2 if len(cams) >= 2 else 1
	f_ok = valid_mask(f_xy, f_n, need)
	t_xy, t_n, _ = fuse(toy)
	# Why: toy seen by both cameras at the same floor spot = on/near the floor; a
	# 'toy' sitting on the ferret is usually the white headpiece.
	toy_ok = (t_n >= need) & (np.hypot(t_xy[:, 0] - f_xy[:, 0], t_xy[:, 1] - f_xy[:, 1]) > 90)
	noise = (fer[0] - fer[1]) / 2 if len(cams) >= 2 else np.zeros_like(f_xy)
	m = session_metrics(t, f_xy, f_ok, t_xy, toy_ok, noise)
	_write_tracks(out_dir / "tracks.csv.gz", t, f_xy, f_ok, f_n, f_dis, t_xy, toy_ok)
	m.update(_meta(row), n_frames=int(n), duration_s=round(float(t[-1] - t[0]), 2),
		fps=round(float(1.0 / np.median(np.diff(t))), 3), cam_disagreement_mm=pct(f_dis, (50, 90)))
	return m


TRACK_KEYS = ("fx", "fy", "farea", "flen", "tx", "ty", "tarea")


def cam_seconds(v: dict, n: int) -> np.ndarray:
	"""Absolute frame times in seconds (NaN where unknown), length n.

	Why unit sniffing: synchronized files are ns, raw rows may be s, ms or ns;
	a 90 fps frame interval tells which.
	"""
	out = np.full(n, np.nan)
	if v.get("ts") is None:
		return out
	ts = np.load(v["ts"], allow_pickle=True).astype(np.float64)
	if v.get("row") is not None and ts.ndim == 2:
		ts = ts[v["row"]]
	ts = ts[:n]
	ok = np.isfinite(ts) & (ts > 0)
	if ok.sum() < 2:
		return out
	d = float(np.median(np.diff(ts[ok])))
	scale = 1e-9 if d > 1e3 else (1e-3 if d > 1.0 else 1.0)
	out[: len(ts)] = np.where(ok, ts * scale, np.nan)
	return out


def align_to_ref(track: dict, t_c: np.ndarray, t_ref: np.ndarray) -> dict:
	"""Resample a camera's per-frame results onto the reference camera's frames.

	Why: raw cameras drop and start frames independently, so frame i ≠ frame i.
	Nearest frame within half an interval; without timestamps, fall back to index.
	"""
	n = len(t_ref)
	okc, okr = np.isfinite(t_c), np.isfinite(t_ref)
	out = {k: np.full(n, np.nan, np.float32) for k in TRACK_KEYS}
	out["bg"] = track["bg"]
	if okc.sum() < 2 or okr.sum() < 2:
		m = min(n, len(track["fx"]))
		for k in TRACK_KEYS:
			out[k][:m] = track[k][:m]
		return out
	tc, ic = t_c[okc], np.nonzero(okc)[0]
	half = 0.5 * float(np.median(np.diff(t_ref[okr])))
	j = np.clip(np.searchsorted(tc, t_ref[okr]), 1, len(tc) - 1)
	near = np.where(np.abs(tc[j - 1] - t_ref[okr]) <= np.abs(tc[j] - t_ref[okr]), j - 1, j)
	good = np.abs(tc[near] - t_ref[okr]) <= half
	dst = np.nonzero(okr)[0][good]
	src = ic[near[good]]
	for k in TRACK_KEYS:
		out[k][dst] = track[k][src]
	return out


def _fill_times(t: np.ndarray) -> np.ndarray:
	"""Frame times with gaps interpolated; nominal fps if none are known."""
	ok = np.isfinite(t)
	idx = np.arange(len(t), dtype=float)
	if ok.sum() < 2:
		return idx / FPS_FALLBACK
	a, b = np.polyfit(idx[ok], t[ok], 1)
	filled = np.interp(idx, idx[ok], t[ok])
	edge = (idx < idx[ok][0]) | (idx > idx[ok][-1])
	filled[edge] = a * idx[edge] + b
	return filled


def _meta(row: dict) -> dict:
	g = lambda k: row.get(k, "")
	return {"record_name": g("record_name"), "animal_id": g("animal_id"),
		"post_natal_day": _num(g("post_natal_day")), "eyes_open_day": _num(g("eyes_open_day")),
		"delayed_vision": g("delayed_vision"), "headpiece": _num(g("num_eye_videos")) not in (None, 0),
		"recording_quality": g("recording quality"), "processing_quality": g("processing quality"),
		"notes": g("notes"), "recording_date": g("recording_date")}


def _write_tracks(path, t, f_xy, f_ok, f_n, f_dis, t_xy, toy_ok) -> None:
	with gzip.open(path, "wt", newline="") as fh:
		w = csv.writer(fh)
		w.writerow(["frame", "t_s", "ferret_x_mm", "ferret_y_mm", "ferret_valid", "n_cams", "cam_disagreement_mm",
			"toy_x_mm", "toy_y_mm", "toy_valid"])
		for i in range(len(t)):
			w.writerow([i, f"{t[i]:.5f}", _f(f_xy[i, 0]), _f(f_xy[i, 1]), int(f_ok[i]), int(f_n[i]), _f(f_dis[i]),
				_f(t_xy[i, 0]), _f(t_xy[i, 1]), int(toy_ok[i])])


def _qa_image(video, corners, series, path, H_ref) -> None:
	t, x, y, s, dist = series
	cap = cv2.VideoCapture(str(video))
	cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // 2))
	ok, f = cap.read()
	if not ok:
		return
	cv2.polylines(f, [corners.astype(np.int32)], True, (0, 255, 255), 3)
	Hinv = np.linalg.inv(H_ref)
	m = np.isfinite(x)
	pts = to_mm(Hinv, x[m][::3], y[m][::3])
	for p in pts[np.isfinite(pts).all(1)].astype(int):
		cv2.circle(f, tuple(p), 2, (0, 0, 255), -1)
	cv2.putText(f, "yellow = floor outline, red = fused ferret track", (12, 30), 0, 0.8, (0, 255, 255), 2)
	cv2.imwrite(str(path), cv2.resize(f, None, fx=0.6, fy=0.6), [cv2.IMWRITE_JPEG_QUALITY, 80])


def _readable(video: Path) -> bool:
	cap = cv2.VideoCapture(str(video))
	return cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0


def _fail(out_dir: Path, row: dict, why: str) -> dict:
	(out_dir / "summary.json").write_text(json.dumps({**_meta(row), "error": why}, indent=2))
	return {"record_name": row["record_name"], "ok": False, "error": why}


def _f(v) -> str:
	return f"{v:.2f}" if np.isfinite(v) else ""


def _r(v, nd: int = 1):
	return round(float(v), nd) if v is not None and np.isfinite(v) else None


def _num(v):
	try:
		return float(re.sub(r"[^\d.\-]", "", str(v))) if str(v).strip() not in ("", "-") else None
	except ValueError:
		return None


def _json(o):
	if isinstance(o, (np.integer,)):
		return int(o)
	if isinstance(o, (np.floating,)):
		return float(o) if np.isfinite(o) else None
	if isinstance(o, np.ndarray):
		return o.tolist()
	return str(o)


# ==========================================================================
# commands
# ==========================================================================

def cmd_calibrate(args) -> None:
	"""Background + corners for the reference camera → calib/. Check qa image."""
	rows = {r["record_name"]: r for r in read_sheet(Path(args.sheet))}
	row = rows.get(args.session)
	if row is None:
		sys.exit(f"{args.session} not in sheet")
	folder = locate_session(row, _path_map(args), build_index(_roots(args)))
	if folder is None:
		sys.exit(f"could not find videos for {args.session}; try --search-root")
	vids = _videos(folder)
	ref = args.ref_cam
	video = vids[ref]["video"]
	n = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT))
	bg = background(video, n)
	cdir = Path(args.out) / "calib"
	cdir.mkdir(parents=True, exist_ok=True)
	if args.pick:
		corners = pick_corners(bg)
	else:
		corners = json.loads(args.corners) if args.corners else REF_CORNERS
	cf = cdir / "calib.json"
	old = json.loads(cf.read_text()) if cf.exists() else {"entries": []}
	entries = old["entries"] if "entries" in old else [old]
	entries = [e for e in entries if e.get("from_session") != args.session]
	bg_file = f"{ref}_bg_{_safe(args.session)}.png"
	cv2.imwrite(str(cdir / bg_file), bg.astype(np.uint8))
	entries.append({"ref_cam": ref, "corners": corners, "bg_file": bg_file,
		"from_session": args.session, "arena_mm": args.arena_mm})
	cf.write_text(json.dumps({"entries": entries}, indent=2))
	img = cv2.cvtColor(cv2.resize(bg.astype(np.uint8), None, fx=1 / SCALE, fy=1 / SCALE), cv2.COLOR_GRAY2BGR)
	cv2.polylines(img, [np.int32(corners)], True, (0, 255, 255), 3)
	for k, (cx, cy) in enumerate(corners):
		cv2.putText(img, ["(0,0)", "(W,0)", "(W,W)", "(0,W)"][k], (int(cx) + 8, int(cy) - 8), 0, 0.9, (0, 255, 255), 2)
	cv2.imwrite(str(cdir / f"calib_check_{_safe(args.session)}.jpg"), img)
	print(f"wrote {cdir}/calib.json ({len(entries)} rig setups) and calib_check_{_safe(args.session)}.jpg — the yellow outline must sit on the floor edges.\n"
		f"If not, rerun with --corners '[[x,y],[x,y],[x,y],[x,y]]' (full-res px, same corner order).")


def pick_corners(bg: np.ndarray) -> list[list[float]]:
	"""Click the 4 floor corners on the full-res background.

	Why: each rig setup needs its own floor outline and only a person can tell
	floor from skirting reliably. Order: the corner you want as (0,0), then
	clockwise (W,0), (W,W), (0,W). z = undo, Enter = accept, Esc = abort.
	"""
	img0 = cv2.cvtColor(cv2.resize(bg.astype(np.uint8), None, fx=1 / SCALE, fy=1 / SCALE), cv2.COLOR_GRAY2BGR)
	pts: list[list[float]] = []
	labels = ["(0,0)", "(W,0)", "(W,W)", "(0,W)"]

	def on_mouse(ev, x, y, flags, _):
		if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
			pts.append([float(x), float(y)])

	win = "click floor corners: (0,0) then clockwise | z undo | Enter accept | Esc abort"
	cv2.namedWindow(win, cv2.WINDOW_NORMAL)
	cv2.resizeWindow(win, 1024, 1024)
	cv2.setMouseCallback(win, on_mouse)
	while True:
		img = img0.copy()
		for k, (x, y) in enumerate(pts):
			cv2.circle(img, (int(x), int(y)), 6, (0, 255, 255), -1)
			cv2.putText(img, labels[k], (int(x) + 8, int(y) - 8), 0, 0.9, (0, 255, 255), 2)
		if len(pts) == 4:
			cv2.polylines(img, [np.int32(pts)], True, (0, 255, 255), 2)
		else:
			cv2.putText(img, f"click {labels[len(pts)]}", (20, 40), 0, 1.0, (0, 255, 255), 2)
		cv2.imshow(win, img)
		key = cv2.waitKey(30) & 0xFF
		if key == ord("z") and pts:
			pts.pop()
		elif key in (13, 10) and len(pts) == 4:
			break
		elif key == 27:
			cv2.destroyAllWindows()
			sys.exit("aborted")
	cv2.destroyAllWindows()
	print("corners:", json.dumps([[round(x) for x in p] for p in pts]))
	return pts


def cmd_run(args) -> None:
	out = Path(args.out)
	rows = read_sheet(Path(args.sheet))
	if args.only:
		keys = [k.strip() for k in args.only.split(",")]
		rows = [r for r in rows if r.get("animal_id") in keys or r["record_name"] in keys]
	index = build_index(_roots(args))
	jobs, missing = [], []
	for r in rows:
		od = out / _safe(r["record_name"])
		if (od / "summary.json").exists() and not args.redo:
			continue
		folder = locate_session(r, _path_map(args), index)
		if folder is None:
			missing.append(r["record_name"])
			continue
		jobs.append({"row": r, "folder": str(folder), "out_dir": str(od), "out_root": str(out),
			"arena_mm": args.arena_mm, "cams": args.cams.split(","), "calib_from": args.calib_from})
	print(f"{len(jobs)} sessions to process, {len(missing)} not found" + (f": {missing}" if missing else ""), flush=True)
	with Pool(args.workers) as pool:
		for k, res in enumerate(pool.imap_unordered(_safe_process, jobs), 1):
			print(f"[{k}/{len(jobs)}] {res}", flush=True)
	(out / "not_found.txt").write_text("\n".join(missing))


def _safe_process(job: dict) -> dict:
	try:
		return process_session(job)
	except Exception as e:  # noqa: BLE001 — one bad session must not stop the batch
		Path(job["out_dir"]).mkdir(parents=True, exist_ok=True)
		(Path(job["out_dir"]) / "error.txt").write_text(traceback.format_exc())
		return {"record_name": job["row"]["record_name"], "ok": False, "error": repr(e)}


AGE_BANDS = [(0, 35, "P<=35"), (36, 42, "P36-42"), (43, 49, "P43-49"), (50, 999, "P>=50")]


def cmd_summarize(args) -> None:
	out = Path(args.out)
	sums = [json.loads(p.read_text()) for p in sorted(out.glob("*/summary.json"))]
	good = [s for s in sums if "error" not in s]
	flat = [_flatten(s) for s in good]
	cols = sorted({k for f in flat for k in f})
	front = ["record_name", "animal_id", "post_natal_day", "eyes_open_day", "delayed_vision", "headpiece"]
	cols = front + [c for c in cols if c not in front]
	with open(out / "all_sessions.csv", "w", newline="") as fh:
		w = csv.DictWriter(fh, cols)
		w.writeheader()
		w.writerows(flat)
	usable = [s for s in good if _usable(s)]
	bands = {}
	for hp, hp_lab in ((True, "headpiece"), (False, "no_headpiece")):
		for lo, hi, lab in AGE_BANDS:
			ss = [s for s in usable if s["headpiece"] == hp and s["post_natal_day"] is not None and lo <= s["post_natal_day"] <= hi]
			bands[f"{lab}|{hp_lab}"] = _band_profile(ss)
	profiles = {"_note": "medians across sessions; usable = ≥2 cameras, valid>0.8, >60 s, floor calibration ECC≥0.6. "
		"Rise accel only from sessions with ≥10 walk→run transitions.", "bands": bands,
		"excluded": {s["record_name"]: _why_not(s) for s in good if not _usable(s)}}
	(out / "profiles_by_age.json").write_text(json.dumps(profiles, indent=2, default=_json))
	print(f"{len(good)} ok / {len(sums) - len(good)} errors → all_sessions.csv, profiles_by_age.json ({len(usable)} usable)")


def _usable(s: dict) -> bool:
	return not _why_not(s)


def _why_not(s: dict) -> str:
	if s["valid_frac"] <= 0.8:
		return "valid_frac<=0.8"
	if s["duration_s"] <= 60:
		return "short"
	if len(s.get("cams_used", [])) < 2:
		return "single camera (no cross-check)"
	if s.get("ecc") is None or s["ecc"] < 0.6:
		return "floor calibration did not match this rig setup (ecc<0.6) — add a calibrate entry for it"
	return ""


def _band_profile(ss: list[dict]) -> dict:
	if not ss:
		return {"n_sessions": 0}
	g = lambda f: [v for v in (f(s) for s in ss) if v is not None]
	med = lambda xs: round(float(np.median(xs)), 4) if xs else None
	return {
		"n_sessions": len(ss), "animals": sorted({s["animal_id"] for s in ss}),
		"ferret_max_speed_mm_s": med(g(lambda s: s["speed_mm_s"].get("p99"))),
		"ferret_peak_speed_mm_s": med(g(lambda s: s["speed_mm_s"].get("max"))),
		"ferret_rise_accel_mm_s2": med(g(lambda s: _rise(s, "p50"))),
		"ferret_rise_accel_fast_mm_s2": med(g(lambda s: _rise(s, "p90"))),
		"rise_accel_sessions": len(g(lambda s: _rise(s, "p50"))),
		"ferret_speed_p95_mm_s": med(g(lambda s: s["speed_mm_s"].get("p95"))),
		"running_frac": med(g(lambda s: s["time_budget"]["running_ge500"])),
		"still_frac": med(g(lambda s: s["time_budget"]["still_lt30"])),
		"ferret_lunge_distance_mm": med(g(lambda s: s["lunge_onset_dist_mm"].get("p50"))),
		"capture_radius_centroid_mm": med(g(lambda s: s["contacts"]["dist_150ms_before_mm"].get("p50"))),
		"engaged_frac": med(g(lambda s: s["engagement"]["engaged_frac"])),
		"engagement_bout_s": med(g(lambda s: s["engagement"]["bout_s"].get("p50"))),
		"engagement_rest_s": med(g(lambda s: s["engagement"]["rest_s"].get("p50"))),
	}


def _rise(s: dict, q: str):
	# Why: with <10 transitions a session median is 1–3 samples, often a 2–3 frame tracking jump.
	r = s["rise_accel_150_500_mm_s2"]
	return r.get(q) if r.get("n", 0) >= 10 else None


def _flatten(d: dict, pre: str = "") -> dict:
	out = {}
	for k, v in d.items():
		key = f"{pre}{k}"
		if isinstance(v, dict):
			out.update(_flatten(v, key + "."))
		elif isinstance(v, list):
			out[key] = json.dumps(v)
		else:
			out[key] = v
	return out


def _roots(args) -> list[Path]:
	return [Path(p) for p in (args.search_root or []) if Path(p).is_dir()]


def _path_map(args) -> list[tuple[str, str]]:
	return [tuple(m.split("=", 1)) for m in (args.path_map or [])]


def _safe(name: str) -> str:
	return re.sub(r"[^\w.\-]", "_", name)


def main(argv=None) -> None:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = p.add_subparsers(dest="cmd", required=True)
	for name in ("calibrate", "run"):
		s = sub.add_parser(name)
		s.add_argument("--sheet", required=True, help="recording sheet exported as CSV or TSV")
		s.add_argument("--out", required=True)
		s.add_argument("--search-root", action="append", help="folder(s) to search for session folders by record_name")
		s.add_argument("--path-map", action="append", help="OLD=NEW prefix rewrite for recording_path")
		s.add_argument("--arena-mm", type=float, default=1000.0)
	c = sub.choices["calibrate"]
	c.add_argument("--session", default="ferret_757_EyeCameras_P41_E13")
	c.add_argument("--ref-cam", default=REF_CAM)
	c.add_argument("--corners", help="JSON [[x,y]x4] full-res px for (0,0),(W,0),(W,W),(0,W)")
	c.add_argument("--pick", action="store_true", help="click the 4 floor corners in a window (needs a display)")
	r = sub.choices["run"]
	r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 4))
	r.add_argument("--cams", default=",".join(OVERHEAD_CAMS), help="camera serials to use, or 'all'")
	r.add_argument("--only", help="comma list of animal_ids or record_names")
	r.add_argument("--redo", action="store_true", help="reprocess sessions that already have summary.json")
	r.add_argument("--calib-from", help="force the calibration entry made from this session (use with --only)")
	s = sub.add_parser("summarize")
	s.add_argument("--out", required=True)
	args = p.parse_args(argv)
	cv2.setNumThreads(2)
	{"calibrate": cmd_calibrate, "run": cmd_run, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
	main()
