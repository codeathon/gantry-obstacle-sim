"""Offline full-rate ferret tracking from frames.u8.

Why: live tracking is ~30 fps on a 4× downsampled mask and learns the parked
toy into its background. Offline we can afford a median background (no ghost
of the toy's start position), full binned resolution, every frame, and blob
shape (length, the two body ends) for reach and stretch filtering.

Needs OpenCV (pip install opencv-python-headless) or scipy for labelling.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from characterize.kinematics import resample

TRACK_COLUMNS = [
	"seq", "frame_index", "t_s", "valid", "x_px", "y_px", "x_mm", "y_mm",
	"area_mm2", "length_mm", "width_mm", "orient_deg",
	"end1_x_mm", "end1_y_mm", "end2_x_mm", "end2_y_mm",
	"toy_x_mm", "toy_y_mm", "toy_blob_area_mm2", "merged",
]


def load_frames(session: Path):
	meta = json.loads((session / "meta.json").read_text())
	h, w = meta["video_shape"]
	idx = _read_csv(session / "frames.csv")
	frames = np.memmap(session / "frames.u8", dtype=np.uint8, mode="r").reshape(-1, h, w)
	n = min(len(frames), len(idx["seq"]))
	return meta, frames[:n], {k: np.asarray(v[:n], float) for k, v in idx.items()}


def frame_times(idx: dict) -> np.ndarray:
	"""Seconds. Why: camera hardware timestamps beat host clock jitter when present."""
	cam = idx["camera_ts_ns"]
	if np.all(cam > 0) and np.all(np.diff(cam) > 0):
		return (cam - cam[0]) * 1e-9 + idx["host_ns"][0] * 1e-9
	return idx["host_ns"] * 1e-9


def background_stack(frames, centre: int, span: int = 3000, samples: int = 61, thresh: float = 20.0):
	"""Median floor with the animal masked out.

	Why: a plain median keeps a ferret that sat in one spot for half the
	samples (resting, pinned on a wall) as 'floor', which then cuts it out
	of every frame. Pass 2 drops each sample's foreground before the median.
	"""
	lo, hi = max(0, centre - span), min(len(frames), centre + span)
	pick = np.linspace(lo, hi - 1, min(samples, hi - lo)).astype(int)
	stack = np.stack([frames[i] for i in pick]).astype(np.float32)
	bg = np.median(stack, axis=0)
	fg = np.abs(stack - bg) > thresh
	try:
		import cv2

		k = np.ones((9, 9), np.uint8)
		fg = np.stack([cv2.dilate(m.astype(np.uint8), k) > 0 for m in fg])
	except ImportError:
		pass
	stack[fg] = np.nan
	clean = np.nanmedian(stack, axis=0)
	# Why: pixels covered in every sample keep the plain median.
	return np.where(np.isfinite(clean), clean, bg).astype(np.uint8)


def retrack(session: Path, chunk: int = 2000, thresh: float = 0.0,
		min_area_mm2: float = 6000.0, max_area_mm2: float = 120000.0) -> Path:
	meta, frames, idx = load_frames(session)
	t = frame_times(idx)
	tel = _read_csv(session / "telemetry.csv")
	mm_per_px = float(meta["gsd_mm_per_px"]) * int(meta.get("video_bin", 1))
	toy_px = _toy_px_at(tel, idx["host_ns"] * 1e-9, int(meta.get("video_bin", 1)))
	mapper = _mm_mapper(meta)
	tracker = _FrameTracker(mm_per_px, thresh, min_area_mm2, max_area_mm2)
	out = session / "tracks.csv"
	with open(out, "w", newline="") as f:
		wr = csv.writer(f)
		wr.writerow(TRACK_COLUMNS)
		for c0 in range(0, len(frames), chunk):
			bg = background_stack(frames, c0 + chunk // 2)
			tracker.set_background(bg)
			for i in range(c0, min(c0 + chunk, len(frames))):
				row = tracker.track(frames[i], toy_px[i])
				wr.writerow(_row(i, idx, t[i], row, mapper, toy_px[i], meta))
	return out


class _FrameTracker:
	def __init__(self, mm_per_px: float, thresh: float,
			min_area_mm2: float = 6000.0, max_area_mm2: float = 120000.0) -> None:
		self.mm_px = mm_per_px
		self.thresh = thresh
		self.bg = None
		self.prev: tuple[float, float] | None = None
		self.toy_area_hist: list[float] = []
		# Why: defaults are 0.25–3× a 380×90 mm ferret footprint; a Sphero or a
		# kit is smaller, so the bounds are settable from analyze --min-area-mm2.
		self.min_area = min_area_mm2 / mm_per_px ** 2
		self.max_area = max_area_mm2 / mm_per_px ** 2
		self.toy_r = 110.0 / mm_per_px

	def set_background(self, bg) -> None:
		self.bg = bg.astype(np.int16)
		if not self.thresh:
			self.thresh = 20.0

	def track(self, img, toy):
		mask = np.abs(img.astype(np.int16) - self.bg) > self.thresh
		labels, stats, cents = _label(mask)
		blobs = [i for i in range(1, len(stats)) if stats[i][4] >= self.min_area * 0.3]
		toy_i = _nearest(blobs, cents, toy, self.toy_r)
		toy_area = float(stats[toy_i][4]) if toy_i is not None else 0.0
		cand = [i for i in blobs if i != toy_i and self.min_area <= stats[i][4] <= self.max_area]
		pick = self._pick(cand, cents, stats)
		merged = self._merged(pick, toy_area)
		if pick is None:
			return {"valid": 0, "toy_area": toy_area, "merged": int(merged)}
		self.prev = (float(cents[pick][0]), float(cents[pick][1]))
		shape = _shape(labels, stats[pick], pick)
		return {"valid": 1, "c": self.prev, "area": float(stats[pick][4]), "toy_area": toy_area, "merged": 0, **shape}

	def _pick(self, cand, cents, stats):
		if not cand:
			return None
		if self.prev is None:
			return max(cand, key=lambda i: stats[i][4])
		# Why: continuity first — a second blob (shadow, hand) must not steal the ID.
		return min(cand, key=lambda i: math.hypot(cents[i][0] - self.prev[0], cents[i][1] - self.prev[1]) - 0.002 * stats[i][4])

	def _merged(self, pick, toy_area: float) -> bool:
		# Why: ferret on the toy = one fat blob at the toy; learn the bare toy size.
		if pick is not None and toy_area > 0:
			self.toy_area_hist.append(toy_area)
			self.toy_area_hist = self.toy_area_hist[-500:]
		if pick is not None or not self.toy_area_hist:
			return False
		return toy_area > 2.0 * float(np.median(self.toy_area_hist))


def _label(mask):
	m = mask.astype(np.uint8)
	try:
		import cv2

		m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
		n, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
		return labels, stats, cents
	except ImportError:
		from scipy import ndimage

		labels, n = ndimage.label(m)
		idx = range(1, n + 1)
		area = ndimage.sum(m, labels, idx) if n else []
		cents = [(0.0, 0.0)] + [(c[1], c[0]) for c in ndimage.center_of_mass(m, labels, idx)]
		objs = ndimage.find_objects(labels)
		stats = [(0, 0, 0, 0, 0)] + [
			(o[1].start, o[0].start, o[1].stop - o[1].start, o[0].stop - o[0].start, a)
			for o, a in zip(objs, area)
		]
		return labels, stats, cents


def _nearest(blobs, cents, p, r: float):
	if not np.all(np.isfinite(p)):
		return None
	best, bd = None, r
	for i in blobs:
		d = math.hypot(cents[i][0] - p[0], cents[i][1] - p[1])
		if d < bd:
			best, bd = i, d
	return best


def _shape(labels, st, i: int) -> dict:
	"""Second moments → body length/width, orientation, both ends of the long axis."""
	x0, y0, w, h = int(st[0]), int(st[1]), int(st[2]), int(st[3])
	ys, xs = np.nonzero(labels[y0:y0 + h, x0:x0 + w] == i)
	xs = xs + x0
	ys = ys + y0
	cx, cy = xs.mean(), ys.mean()
	cov = np.cov(np.vstack([xs - cx, ys - cy])) if len(xs) > 2 else np.eye(2)
	evals, evecs = np.linalg.eigh(cov)
	major = evecs[:, 1]
	proj = (xs - cx) * major[0] + (ys - cy) * major[1]
	return {
		"length_px": 4.0 * math.sqrt(max(evals[1], 0.0)),
		"width_px": 4.0 * math.sqrt(max(evals[0], 0.0)),
		"orient": math.degrees(math.atan2(major[1], major[0])),
		# Why: extreme pixels along the body axis — one of these is the nose.
		"e1": (cx + major[0] * proj.max(), cy + major[1] * proj.max()),
		"e2": (cx + major[0] * proj.min(), cy + major[1] * proj.min()),
	}


def _mm_mapper(meta: dict):
	from vision.ground_calib import ground_cam_for_serial, px_to_arena

	ground = ground_cam_for_serial(meta.get("camera_serial", ""))
	b = int(meta.get("video_bin", 1))
	gsd = float(meta["gsd_mm_per_px"])
	if ground is not None:
		# Why: same Charuco plane mapping as live; binned px → full-res px first.
		return lambda u, v: px_to_arena(ground, (u + 0.5) * b - 0.5, (v + 0.5) * b - 0.5)
	return lambda u, v: (((u + 0.5) * b - 0.5) * gsd, ((v + 0.5) * b - 0.5) * gsd)


def _toy_px_at(tel: dict, t_frames: np.ndarray, bin_px: int) -> np.ndarray:
	t = np.asarray(tel["host_ns"], float) * 1e-9
	xs = resample(t, np.asarray(tel["toy_x_px"], float), t_frames)
	ys = resample(t, np.asarray(tel["toy_y_px"], float), t_frames)
	return np.stack([xs / bin_px, ys / bin_px], axis=1)


def _row(i, idx, t, r, mapper, toy_px, meta) -> list:
	b = int(meta.get("video_bin", 1))
	mm_px = float(meta["gsd_mm_per_px"]) * b
	toy_mm = mapper(*toy_px) if np.all(np.isfinite(toy_px)) else (float("nan"), float("nan"))
	base = [i, int(idx["frame_index"][i]), f"{t:.6f}", r["valid"]]
	tail = [f"{toy_mm[0]:.2f}", f"{toy_mm[1]:.2f}", f"{r['toy_area'] * mm_px ** 2:.0f}", r["merged"]]
	if not r["valid"]:
		return base + [""] * 12 + tail
	xm, ym = mapper(*r["c"])
	e1 = mapper(*r["e1"])
	e2 = mapper(*r["e2"])
	return base + [
		f"{r['c'][0]:.2f}", f"{r['c'][1]:.2f}", f"{xm:.2f}", f"{ym:.2f}",
		f"{r['area'] * mm_px ** 2:.0f}", f"{r['length_px'] * mm_px:.1f}", f"{r['width_px'] * mm_px:.1f}",
		f"{r['orient']:.1f}", f"{e1[0]:.2f}", f"{e1[1]:.2f}", f"{e2[0]:.2f}", f"{e2[1]:.2f}",
	] + tail


def _read_csv(path: Path) -> dict:
	with open(path, newline="") as f:
		rows = list(csv.reader(f))
	head, body = rows[0], rows[1:]
	out: dict[str, list] = {h: [] for h in head}
	for r in body:
		for h, v in zip(head, r):
			out[h].append(_num(v))
	return out


def _num(v: str):
	if v == "":
		return float("nan")
	try:
		return float(v)
	except ValueError:
		return v
