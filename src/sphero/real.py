"""Real Sphero over BLE via spherov2 (bleak). Model-agnostic: BOLT, Mini, SPRK+.

	pip install spherov2 bleak

Why a worker thread: every spherov2 command blocks until the toy answers and then sleeps
cmd_safe_interval (75–120 ms). Called from the chase loop that would stall the camera, so
the loop only posts the newest wanted command and this thread sends it — older unsent
commands are dropped, like the camera's LatestImageOnly.
"""

from __future__ import annotations

import threading
import time
from collections import deque


def _import_spherov2():
	try:
		from spherov2 import scanner
		from spherov2.sphero_edu import SpheroEduAPI
		from spherov2.utils import ToyUtil
	except ImportError as exc:
		raise RuntimeError("spherov2 is not installed: pip install spherov2 bleak") from exc
	return scanner, SpheroEduAPI, ToyUtil


def list_spheros(timeout_s: float = 5.0) -> list[str]:
	"""Every BLE device whose name looks like a Sphero (SM = Mini, SB = BOLT, …)."""
	from spherov2.adapter.bleak_adapter import BleakAdapter

	_import_spherov2()
	devs = BleakAdapter.scan_toys(timeout_s)
	return [f"{d.name} ({_toy_class(d.name).toy_type.display_name}, {d.address})"
		for d in devs if d.name and _toy_class(d.name) is not None]


def _toy_class(name: str):
	"""spherov2 toy class from the advertised name prefix (SM = Mini, SB = BOLT). Why not
	spherov2's own matching: it insists on the hyphen ('SM-'), we accept either spelling."""
	from spherov2.toy.bolt import BOLT
	from spherov2.toy.mini import Mini
	from spherov2.toy.sphero import Sphero

	n = (name or "").upper()
	for prefix, cls in (("SM", Mini), ("SB", BOLT), ("SPHERO", Sphero)):
		if n.startswith(prefix):
			return cls
	return None


def _norm(name: str | None) -> str:
	return (name or "").upper().replace("-", "")


def find_sphero(name: str | None, timeout_s: float):
	"""Toy object for spherov2. name matches case-insensitively with or without the hyphen
	('SM-6399' = 'sm6399'); None = the first Sphero-looking device."""
	from spherov2.adapter.bleak_adapter import BleakAdapter

	scanner, _, _ = _import_spherov2()
	for dev in BleakAdapter.scan_toys(timeout_s):
		cls = _toy_class(dev.name)
		if cls is not None and (not name or _norm(dev.name) == _norm(name)):
			return cls(dev, BleakAdapter)
	if name:
		# Why: spherov2's own exact-name scan, which found the rig's Mini as 'SM-6399'.
		try:
			return scanner.find_toy(toy_name=name, timeout=timeout_s)
		except Exception as exc:  # noqa: BLE001 — spherov2's ToyNotFoundError says nothing useful
			raise RuntimeError(f"Sphero {name} not found over Bluetooth. Wake it (a few seconds on the charger, or "
				"shake it), check `--list` shows it, `bluetoothctl power on`, and that no phone app holds it.") from exc
	raise RuntimeError("no Sphero found (charged, awake, BLE on?)")


class Spherov2Driver:
	"""SpheroDriver on spherov2. name=None connects to the first toy the scan finds."""

	# Why: re-send an unchanged roll this often; spherov2's own EduAPI re-sends every
	# 0.8 s, and some firmware stops a roll it has not heard about for a while.
	KEEPALIVE_S = 0.5
	BATTERY_PERIOD_S = 10.0

	def __init__(self, name: str | None = None, scan_timeout_s: float = 10.0) -> None:
		self.name = name or ""
		self.model = ""
		self._scan_timeout = scan_timeout_s
		self._toy = None
		self._api = None
		self._util = None
		self._lock = threading.Lock()
		self._wake = threading.Event()
		self._stop_evt = threading.Event()
		self._want: tuple[int, int] = (0, 0)
		self._led: tuple[int, int, int] | None = None
		self._battery: float | None = None
		self._thread: threading.Thread | None = None
		self.acks: deque[tuple[float, float]] = deque(maxlen=5000)  # (posted, acknowledged) s
		self._posted = 0.0
		self._posted_wall = 0.0
		# Why: (posted, send start, send done, heading, speed) in wall-clock s, the rig's clock,
		# so a trial can split its loop delay into waiting for the BLE slot and the send itself.
		self.sends: deque[tuple[float, float, float, int, int]] = deque(maxlen=20000)
		self.errors = 0

	def connect(self) -> None:
		_, edu, util = _import_spherov2()
		toy = find_sphero(self.name or None, self._scan_timeout)
		self._toy, self._util = toy, util
		# Why display_name: it is the NOMINAL_CAPS key ('Sphero Mini', 'Sphero BOLT').
		self.name, self.model = toy.name or self.name, toy.toy_type.display_name
		# Why EduAPI as the context: it wakes the toy and sets its start state; its own
		# speed stays 0, so its background re-send never fights our commands.
		self._api = edu(toy)
		self._api.__enter__()
		self._read_battery()
		self._thread = threading.Thread(target=self._worker, name="sphero-ble", daemon=True)
		self._thread.start()

	def close(self) -> None:
		if self._api is None:
			return
		self.stop()
		time.sleep(0.3)
		self._stop_evt.set()
		self._wake.set()
		if self._thread is not None:
			self._thread.join(timeout=2.0)
		api, self._api = self._api, None

		def _bye() -> None:
			try:
				self._util.roll_stop(self._toy, self._want[0], False)
			finally:
				api.__exit__(None, None, None)

		# Why a time limit: spherov2's BLE disconnect took 92 s on the rig (4 Dec 2026)
		# after the run had ended; the ball is already stopped, so do not wait for it.
		t = threading.Thread(target=_bye, name="sphero-close", daemon=True)
		t.start()
		t.join(timeout=5.0)

	def roll(self, heading_deg: float, speed: int) -> None:
		with self._lock:
			self._want = (int(round(heading_deg)) % 360, max(0, min(255, int(round(speed)))))
			self._posted = time.monotonic()
			self._posted_wall = time.time()
		self._wake.set()

	def stop(self) -> None:
		self.roll(self._want[0], 0)

	def set_led(self, r: int, g: int, b: int) -> None:
		with self._lock:
			self._led = (r, g, b)
		self._wake.set()

	def battery_pct(self) -> float | None:
		return self._battery

	def _worker(self) -> None:
		sent: tuple[int, int] | None = None
		last_send = last_batt = time.monotonic()
		while not self._stop_evt.is_set():
			self._wake.wait(self.KEEPALIVE_S / 2)
			self._wake.clear()
			with self._lock:
				want, posted, led, self._led = self._want, self._posted, self._led, None
				posted_wall = self._posted_wall
			now = time.monotonic()
			try:
				if led is not None:
					self._util.set_main_led(self._toy, *led, is_user_color=False)
				if want != sent or (want[1] > 0 and now - last_send > self.KEEPALIVE_S):
					t_send = time.time()
					self._util.roll_start(self._toy, *want)
					self.acks.append((posted, time.monotonic()))
					self.sends.append((posted_wall, t_send, time.time(), *want))
					sent, last_send = want, time.monotonic()
				if now - last_batt > self.BATTERY_PERIOD_S:
					self._read_battery()
					last_batt = now
			except Exception:  # noqa: BLE001 — a dropped BLE packet must not kill the loop
				self.errors += 1

	def _read_battery(self) -> None:
		toy = self._toy
		try:
			if hasattr(toy, "get_battery_percentage"):
				self._battery = float(toy.get_battery_percentage())
				return
			if hasattr(toy, "get_battery_voltage"):
				self._battery = volts_to_pct(float(toy.get_battery_voltage()))
		except Exception:  # noqa: BLE001 — battery is advisory; keep driving
			self.errors += 1


def volts_to_pct(v: float) -> float:
	# Why: single LiPo cell; 3.5 V is where Spheros start to brown out, 4.1 V is charged.
	return max(0.0, min(100.0, (v - 3.5) / (4.1 - 3.5) * 100.0))
