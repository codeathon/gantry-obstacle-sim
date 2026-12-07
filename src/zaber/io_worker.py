"""Talk to the X-MCC from a background thread, so the camera loop never waits on the serial port.

Why (rig profile, 4 Dec 2026): each X-MCC round trip takes ~11 ms even with the FTDI
latency timer at 1 ms, and the chase loop made ~11 of them per camera frame (position
reads from several places, the soft-limit check, two velocity commands). That held the
loop at ~10 fps of the camera's 169. Here one thread polls the encoders continuously and
sends the newest velocity command between the two axis reads; the loop only ever reads
the latest cached position and drops in a command, both without touching the port.

A newer command replaces an unsent one (only the latest velocity matters). stop() is not
queued: the gantry sends it directly (zaber_motion is safe to call from two threads).

Pipelined mode (async_ops given): each cycle sends both axis commands and both position
reads at once with zaber_motion's *_async calls, so a cycle costs about one round trip
instead of four. Why: the rig recording of 4 Dec 2026 showed a ~200 ms lag from command to
encoder velocity with sequential calls (two ~37 ms reads + two ~30 ms sends per cycle, the
newest command waiting up to a whole cycle).

One-request reads and unawaited sends (async_ops as a dict with "read", "send_x", "send_y"):
"read" fetches both positions in one controller request, and speed commands are started
without the pass waiting for their replies (a reply error is still reported through
on_error). Why: the 98113f6 rig run still took ~34 ms a pass against an 11–13 ms round
trip — the X-MCC answers one request at a time, so four per pass queued up.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time

# Why: on the rig (4 Dec 2026) an 11 ms X-MCC round trip took ~37 ms from this thread while
# the camera loop ran at 148 fps — the reply waits for the GIL, handed over only every 5 ms
# by default, several times per call. 1 ms hand-overs cut that wait at little cost.
SWITCH_INTERVAL_S = 0.001


class GantryIo(threading.Thread):
	def __init__(self, read_x, read_y, send_vel, on_error, async_ops=None) -> None:
		super().__init__(name="zaber-io", daemon=True)
		self._read_x, self._read_y, self._send, self._on_error = read_x, read_y, send_vel, on_error
		# (read_x(), read_y(), send_x(v, a), send_y(v, a)) coroutine functions, or None.
		self._async = async_ops
		self._lock = threading.Lock()
		self._cmd: tuple | None = None
		self._running = True
		# Latest encoder state: x, y (mm), vx, vy (mm/s), monotonic time of the read.
		self.state = (0.0, 0.0, 0.0, 0.0, 0.0)
		self.rtt_ms = 0.0
		self.polls = 0

	def submit(self, cmd: tuple) -> None:
		with self._lock:
			self._cmd = cmd

	def clear(self) -> None:
		with self._lock:
			self._cmd = None

	def shutdown(self, timeout: float = 1.0) -> None:
		self._running = False
		self.join(timeout)

	def run(self) -> None:
		if sys.getswitchinterval() > SWITCH_INTERVAL_S:
			sys.setswitchinterval(SWITCH_INTERVAL_S)
		if self._async is not None:
			asyncio.run(self._run_async())
			return
		while self._running:
			try:
				self._send_pending()
				t0 = time.perf_counter()
				x = self._read_x()
				self._send_pending()  # Why: a command waits at most one axis read (~11 ms)
				y = self._read_y()
				self.rtt_ms = (time.perf_counter() - t0) * 1e3
				self._store(x, y, time.monotonic())
			except Exception as exc:  # noqa: BLE001 — keep polling; the loop reads staleness
				self._on_error(exc)
				time.sleep(0.05)

	async def _run_async(self) -> None:
		ops = self._async
		if not isinstance(ops, dict):  # (read_x, read_y, send_x, send_y): both reads per pass
			rx, ry, sx, sy = ops

			async def read_both():
				return tuple(await asyncio.gather(rx(), ry()))

			ops = {"read": read_both, "send_x": sx, "send_y": sy}
		inflight: set = set()
		while self._running:
			self._start_sends(ops, inflight)
			try:
				t0 = time.perf_counter()
				x, y = await ops["read"]()
				self.rtt_ms = (time.perf_counter() - t0) * 1e3
				self._store(x, y, time.monotonic())
			except Exception as exc:  # noqa: BLE001 — keep polling; the loop reads staleness
				self._on_error(exc)
				await asyncio.sleep(0.05)
		if inflight:
			await asyncio.gather(*inflight, return_exceptions=True)

	def _start_sends(self, ops: dict, inflight: set) -> None:
		"""Start the newest command's two axis sends without waiting for their replies.
		Why one at a time: a command waits while the previous one is still in flight, so
		sends never pile up; a newer command replaces it meanwhile (only the latest counts)."""
		if inflight:
			return
		with self._lock:
			cmd, self._cmd = self._cmd, None
		if cmd is None:
			return
		vx, vy, ax, ay = cmd
		for coro in (ops["send_x"](vx, ax), ops["send_y"](vy, ay)):
			task = asyncio.ensure_future(coro)
			inflight.add(task)
			task.add_done_callback(self._sent)
			task.add_done_callback(inflight.discard)

	def _sent(self, task) -> None:
		if not task.cancelled() and task.exception() is not None:
			self._on_error(task.exception())

	def _send_pending(self) -> None:
		with self._lock:
			cmd, self._cmd = self._cmd, None
		if cmd is not None:
			self._send(*cmd)

	def _store(self, x: float, y: float, now: float) -> None:
		px, py, pvx, pvy, pt = self.state
		vx = vy = 0.0
		if pt > 0.0 and now - pt > 1e-4:
			vx, vy = (x - px) / (now - pt), (y - py) / (now - pt)
		self.state = (x, y, vx, vy, now)  # Why: one tuple assignment is atomic for readers
		self.polls += 1
