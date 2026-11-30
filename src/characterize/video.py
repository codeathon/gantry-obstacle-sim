"""Full-rate frame capture beside the tracker.

Why: the live AnimalDetector costs ~30 ms per 1920×1200 frame, so with
LatestImageOnly the chase loop only sees ~30 fps at 4 px resolution. That is
fine for driving the toy but useless for acceleration. TapGrabber drains the
camera on its own thread, writes every frame to disk, and hands the newest
one to the tracker. Offline retracking then works at full rate.
"""

from __future__ import annotations

import csv
import queue
import shutil
import threading
import time
from pathlib import Path

from basler.types import CameraFrame


def bin_frame(frame: CameraFrame, bin_px: int):
	"""Mono8 bytes → binned uint8 array. Why: 2×2 keeps 2 mm/px at 1/4 the disk."""
	import numpy as np

	img = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height_px, frame.width_px)
	if bin_px <= 1:
		return img
	h = (frame.height_px // bin_px) * bin_px
	w = (frame.width_px // bin_px) * bin_px
	img = img[:h, :w]
	try:
		import cv2

		return cv2.resize(img, (w // bin_px, h // bin_px), interpolation=cv2.INTER_AREA)
	except ImportError:
		return img.reshape(h // bin_px, bin_px, w // bin_px, bin_px).mean((1, 3)).astype(np.uint8)


class FrameWriter:
	"""Appends frames to frames.u8 on its own thread. Why: disk stalls must not stall grabs."""

	def __init__(self, session_dir: Path, bin_px: int = 2, max_queue: int = 400) -> None:
		self.bin_px = bin_px
		self.shape: tuple[int, int] | None = None
		self.written = 0
		self.dropped = 0
		self._raw = open(session_dir / "frames.u8", "wb", buffering=8 << 20)
		self._idx_f = open(session_dir / "frames.csv", "w", newline="")
		self._idx = csv.writer(self._idx_f)
		self._idx.writerow(["seq", "frame_index", "camera_ts_ns", "host_ns"])
		self._q: queue.Queue = queue.Queue(maxsize=max_queue)
		self._t = threading.Thread(target=self._run, name="frame-writer", daemon=True)
		self._t.start()

	def submit(self, frame: CameraFrame) -> None:
		if frame.pixels is None or not frame.grab_ok:
			return
		try:
			self._q.put_nowait(frame)
		except queue.Full:
			# Why: count, never block — a blocked grab thread drops more frames.
			self.dropped += 1

	def close(self) -> None:
		self._q.put(None)
		self._t.join(timeout=30)
		self._raw.close()
		self._idx_f.close()

	def _run(self) -> None:
		while True:
			frame = self._q.get()
			if frame is None:
				return
			img = bin_frame(frame, self.bin_px)
			if self.shape is None:
				self.shape = (int(img.shape[0]), int(img.shape[1]))
			elif self.shape != img.shape:
				# Why: frames.u8 is fixed-stride; an AOI change would corrupt it.
				self.dropped += 1
				continue
			self._raw.write(img.tobytes())
			self._idx.writerow([self.written, frame.frame_index, frame.camera_ts_ns, frame.host_time_ns])
			self.written += 1


class TapGrabber:
	"""AceGrabber wrapper: grab thread → (FrameWriter, latest-frame slot)."""

	def __init__(self, inner, writer: FrameWriter | None = None, timeout_ms: int = 50) -> None:
		self._inner = inner
		self._writer = writer
		self._lock = threading.Lock()
		self._latest: CameraFrame | None = None
		self._on = threading.Event()
		self._thread: threading.Thread | None = None
		self._grab_timeout_ms = timeout_ms
		# Why: only record while a trial runs — warmup/pauses are wasted disk.
		self.recording = False
		self.grabbed = 0

	def __getattr__(self, name: str):
		# Why: HuntSim/Experiment read backend, fov(), serial, model off the grabber.
		return getattr(self._inner, name)

	def open(self) -> None:
		self._inner.open()

	def configure(self) -> None:
		self._inner.configure()

	def start_grabbing(self) -> None:
		self._inner.start_grabbing()
		if hasattr(self._inner, "timeout_ms"):
			self._inner.timeout_ms = self._grab_timeout_ms
		self._on.set()
		self._thread = threading.Thread(target=self._run, name="ace-tap", daemon=True)
		self._thread.start()

	def stop_grabbing(self) -> None:
		self._on.clear()
		if self._thread is not None:
			self._thread.join(timeout=2)
			self._thread = None
		self._inner.stop_grabbing()

	def retrieve_frame(self) -> CameraFrame | None:
		# Why: newest frame once, like LatestImageOnly — tracker never sees a backlog.
		with self._lock:
			frame, self._latest = self._latest, None
		return frame

	def close(self) -> None:
		self.stop_grabbing()
		self._inner.close()

	def _run(self) -> None:
		while self._on.is_set():
			frame = self._inner.retrieve_frame()
			if frame is None:
				time.sleep(0.0005)
				continue
			self.grabbed += 1
			if self.recording and self._writer is not None:
				self._writer.submit(frame)
			with self._lock:
				self._latest = frame


def check_disk(session_dir: Path, width_px: int, height_px: int, fps: float, bin_px: int, minutes: float) -> str:
	"""Warn early. Why: 200 fps 2×2-binned Mono8 is ~115 MB/s (~7 GB/min)."""
	per_s = (width_px // bin_px) * (height_px // bin_px) * fps
	need = per_s * 60.0 * minutes
	free = shutil.disk_usage(session_dir).free
	msg = (
		f"video: {width_px // bin_px}x{height_px // bin_px} @ {fps:.0f} fps ≈ "
		f"{per_s / 1e6:.0f} MB/s; {minutes:.0f} min ≈ {need / 1e9:.1f} GB; free {free / 1e9:.0f} GB"
	)
	if need > free * 0.9:
		msg += "  ** NOT ENOUGH DISK — use --video bin4, --video-minutes, or another --out **"
	return msg
