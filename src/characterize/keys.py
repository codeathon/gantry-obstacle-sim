"""Single-key operator input on a terminal. Why: hands stay free for the ferret."""

from __future__ import annotations

import queue
import sys
import threading


class OperatorKeys:
	def __init__(self) -> None:
		self.q: queue.Queue[str] = queue.Queue()
		self._old = None
		self._stop = threading.Event()
		self._t = threading.Thread(target=self._run, name="operator-keys", daemon=True)

	def start(self) -> None:
		if sys.stdin.isatty():
			try:
				import termios
				import tty

				fd = sys.stdin.fileno()
				self._old = termios.tcgetattr(fd)
				tty.setcbreak(fd)
			except (ImportError, OSError):
				self._old = None
		self._t.start()

	def poll(self) -> list[str]:
		out = []
		while True:
			try:
				out.append(self.q.get_nowait())
			except queue.Empty:
				return out

	def close(self) -> None:
		self._stop.set()
		if self._old is not None:
			import termios

			termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)

	def _run(self) -> None:
		# Why: cbreak gives single chars; without a tty fall back to whole lines.
		while not self._stop.is_set():
			try:
				ch = sys.stdin.read(1)
			except (OSError, ValueError):
				# Why: pytest / daemons have no readable stdin — run without keys.
				return
			if not ch:
				return
			if not ch.isspace() or ch == " ":
				self.q.put(ch.lower())
