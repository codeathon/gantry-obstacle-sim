"""Save the run's camera frames as an MP4 with the tracking drawn on (--save-video).

Why from the run itself: the prey run holds the overhead Basler, so pylon Viewer cannot
record at the same time; a video written here has the same frames the tracker saw, each
stamped with the session time (t_s in recording.csv) for a frame-exact cross-check.

Encoding runs in a background thread through ffmpeg (libx264, -preset veryfast); the
chase loop only hands over a half-size copy and never waits: when the writer falls
behind, frames are dropped and counted rather than slowing the loop.

Why fragmented MP4 and ffmpeg in its own session: a plain MP4 is unplayable until ffmpeg
writes its index at the end, and Ctrl-C reached ffmpeg too and killed it first (rig,
8 Dec 2026: a 0.8 MB video with no index). Now Ctrl-C only stops the run, which then
closes the video, and even a crash leaves every fragment (2 s at most) up to then playable.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
from pathlib import Path


class VideoSaver:
	def __init__(self, path: Path, fps: float, width: int, height: int, scale: int = 2, max_queue: int = 400) -> None:
		self.path, self.scale = Path(path), scale
		# Why even: libx264 with yuv420p needs even sides; the odd row/column is cropped.
		self.w, self.h = (width // scale) // 2 * 2, (height // scale) // 2 * 2
		self.q: queue.Queue = queue.Queue(maxsize=max_queue)
		self.dropped = self.written = 0
		self.error: str | None = None
		exe = shutil.which("ffmpeg")
		if exe is None:
			self.error, self.proc = "ffmpeg not found; no video saved", None
			return
		self.proc = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
			"-s", f"{self.w}x{self.h}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
			"-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-g", "50", "-flush_packets", "1",
			str(self.path)], stdin=subprocess.PIPE, start_new_session=True)
		self.thread = threading.Thread(target=self._work, name="video-saver", daemon=True)
		self.thread.start()

	def put(self, pixels: bytes, width: int, height: int, ball_px, ferret_px, label: str, color=(0, 255, 255),
			lines=None, trail=None, nose_px=None) -> None:
		"""ball_px / ferret_px: full-resolution pixel (x, y) or None; lines: polylines to draw
		(the ball test's planned route), trail: the ball's recent path; both full-res px."""
		if self.proc is None:
			return
		import numpy as np

		small = np.frombuffer(pixels, np.uint8).reshape(height, width)[:: self.scale, :: self.scale][: self.h, : self.w].copy()
		try:
			self.q.put_nowait((small, ball_px, ferret_px, label, color, lines, list(trail) if trail else None, nose_px))
		except queue.Full:
			self.dropped += 1

	def _work(self) -> None:
		import cv2

		while True:
			item = self.q.get()
			if item is None:
				break
			small, ball, fer, label, color, lines, trail, nose = item
			img = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
			s = self.scale
			self._paths(cv2, img, lines, trail)
			if fer is not None:
				cv2.circle(img, (int(fer[0] / s), int(fer[1] / s)), 17, (0, 0, 255), 2)
				if nose is not None:  # heading line, body centre → nose, and a dot on the nose
					cv2.line(img, (int(fer[0] / s), int(fer[1] / s)), (int(nose[0] / s), int(nose[1] / s)), (255, 0, 255), 1, cv2.LINE_AA)
					cv2.circle(img, (int(nose[0] / s), int(nose[1] / s)), 5, (255, 0, 255), -1)
			if ball is not None:
				cv2.circle(img, (int(ball[0] / s), int(ball[1] / s)), 15, (0, 220, 0), 2)
			cv2.putText(img, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
			try:
				self.proc.stdin.write(img.tobytes())
				self.written += 1
			except (BrokenPipeError, OSError) as exc:
				self.error = f"ffmpeg stopped: {exc}"
				break

	def _paths(self, cv2, img, lines, trail) -> None:
		import numpy as np

		s = self.scale
		for pl in lines or []:
			cv2.polylines(img, [np.int32([(x / s, y / s) for x, y in pl])], False, (255, 80, 0), 1, cv2.LINE_AA)
		if trail and len(trail) > 1:
			cv2.polylines(img, [np.int32([(x / s, y / s) for x, y in trail])], False, (0, 220, 0), 1, cv2.LINE_AA)

	def close(self) -> dict:
		"""Finish the file. Never blocks for long. Why: when ffmpeg had died (Ctrl-C reached
		it, before it ran in its own session) the writer thread had stopped, the queue was
		full, and a blocking put of the end marker hung the run after the trial (8 Dec 2026)."""
		if self.proc is None:
			return {"path": None, "error": self.error}
		if self.thread.is_alive():
			print(f"saving video ({self.q.qsize()} frames to write)…")
		self._end_marker()
		self.thread.join(timeout=30.0)
		if self.thread.is_alive():
			self.error = self.error or "video writer did not finish in 30 s; the file has what was written"
		try:
			self.proc.stdin.close()
			self.proc.wait(timeout=20.0)
		except Exception as exc:  # noqa: BLE001 — a failed video must not lose the run's data
			self.proc.kill()
			self.error = self.error or repr(exc)
		return {"path": str(self.path), "frames": self.written, "dropped": self.dropped, "error": self.error}

	def _end_marker(self) -> None:
		while True:
			try:
				self.q.put_nowait(None)
				return
			except queue.Full:
				if not self.thread.is_alive():
					return
				try:
					self.q.get_nowait()  # Why: drop the oldest frame rather than wait for room
					self.dropped += 1
				except queue.Empty:
					pass
