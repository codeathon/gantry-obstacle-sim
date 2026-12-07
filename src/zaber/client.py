"""Zaber Motion Library wrapper. In-memory unless serial axes are attached."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass

from zaber.io_worker import GantryIo
from zaber.motion import HardwareSettings, load_zml, serial_candidates
from zaber.workspace import clip_xy


@dataclass
class ApiCall:
	t_s: float
	name: str
	detail: str
	rtt_ms: float


class ZaberGantry:
	"""Connection.open_serial_port + detect_devices + lockstep X if XXY.

	Without axes this is the in-memory stub used by unit tests.
	"""

	def __init__(
		self,
		settings: HardwareSettings | None = None,
		*,
		x_axis: object | None = None,
		y_axis: object | None = None,
		use_serial: bool = False,
	) -> None:
		self.settings = settings or HardwareSettings()
		self.calls: list[str] = []
		self.connected = False
		self.homed = False
		self.last_rtt_ms = 4.0
		self._x = 0.0
		self._y = 0.0
		self._vx = 0.0
		self._vy = 0.0
		self._x_axis = x_axis
		self._y_axis = y_axis
		self._conn = None
		self._units = None
		self._last_poll_s = 0.0
		self._prev_poll_s = 0.0
		self._cmd_vx = 0.0
		self._cmd_vy = 0.0
		self._log: deque[ApiCall] = deque(maxlen=12)
		# Why: only factory hardware path scans USB; stubs must not open /dev/ttyUSB.
		self._use_serial = use_serial
		self._io: GantryIo | None = None

	def connect(self) -> None:
		# Why: open USB CDC to X-MCC here, not in experiment.
		self._note("connect", self.settings.port or "stub")
		if self._x_axis is not None:
			self.connected = True
			self._apply_device_limits()
			self._refresh(force=True)
			return
		if self._use_serial:
			self._open_serial()
			return
		self.connected = True

	def close(self) -> None:
		# Why: release the serial port so another process can claim the gantry.
		self._note("close", "")
		if self._io is not None:
			self._io.shutdown()
			self._io = None
		if self._conn is not None:
			_stop(self._x_axis)
			_stop(self._y_axis)
			self._conn.close()
			self._conn = None
		self.connected = False

	def home(self) -> None:
		# Why: absolute moves need a homed reference on each axis.
		self._note("home", f"arena=({self.settings.home_x_mm:.1f},{self.settings.home_y_mm:.1f})")
		if self._x_axis is None:
			self.homed = True
			self._x = self._y = 0.0
			self._vx = self._vy = 0.0
			return
		self._home_hardware()
		self._sync_io()

	def get_xy(self) -> tuple[float, float]:
		# Why: prey XY must come from encoder, not from the camera track.
		self._refresh()
		return self._x, self._y

	def get_velocity(self) -> tuple[float, float]:
		# Why: HUD and stale-stop use encoder speed, not commanded speed.
		self._refresh()
		return self._vx, self._vy

	@property
	def position_age_s(self) -> float:
		"""How old the encoder position is (0 for the stub and the synchronous path)."""
		if self._io is None:
			return 0.0
		return max(0.0, time.monotonic() - self._io.state[4])

	def peek_xy(self) -> tuple[float, float]:
		# Why: HUD must not trigger another X-MCC poll after chase_feed.
		return self._x, self._y

	def peek_velocity(self) -> tuple[float, float]:
		return self._vx, self._vy

	def is_busy(self) -> bool:
		# Why: HUD/chase must not add two is_busy serial RTTs on every snapshot.
		return (self._vx * self._vx + self._vy * self._vy) ** 0.5 > 1.0

	def step(self, dt_s: float = 0.0, t_s: float = 0.0) -> None:
		# Why: firmware integrates motion; SimulatedGantry is the one that steps.
		del dt_s, t_s

	def move_absolute(
		self,
		x_mm: float,
		y_mm: float,
		speed_mm_s: float = 0.0,
		accel_mm_s2: float = 0.0,
		wait_until_idle: bool = False,
	) -> None:
		# Why: wait_until_idle=False lets chase preempt, like pylon-track NI moves.
		x_mm, y_mm = self._clip(x_mm, y_mm)
		self._note("move_absolute", f"p=({x_mm:.1f},{y_mm:.1f}) wait={wait_until_idle}")
		if self._x_axis is None:
			self._x, self._y = x_mm, y_mm
			if wait_until_idle:
				self._vx = self._vy = 0.0
			return
		self._move_abs_hw(x_mm, y_mm, speed_mm_s, accel_mm_s2, wait_until_idle)
		if wait_until_idle:
			self._sync_io()

	def move_velocity(self, vx_mm_s: float, vy_mm_s: float) -> None:
		# Why: live hunt is continuous velocity, not discrete flee points.
		vx_mm_s, vy_mm_s = self._cap_vel(vx_mm_s, vy_mm_s)
		if self._same_vel_cmd(vx_mm_s, vy_mm_s):
			return
		dvx, dvy = vx_mm_s - (self._cmd_vx or 0.0), vy_mm_s - (self._cmd_vy or 0.0)
		self._cmd_vx, self._cmd_vy = vx_mm_s, vy_mm_s
		self._note("move_velocity", f"v=({vx_mm_s:.0f},{vy_mm_s:.0f})")
		if self._x_axis is None:
			self._vx, self._vy = vx_mm_s, vy_mm_s
			return
		acc = split_accel(dvx, dvy, self.settings.max_accel_mm_s2)
		if self._io is not None:
			self._io.submit((vx_mm_s, vy_mm_s, *acc))
			return
		self._move_vel_hw(vx_mm_s, vy_mm_s, *acc)

	def stop(self) -> None:
		# Why: trial end and stale frames must decelerate both axes.
		self._note("stop", "")
		self._cmd_vx = self._cmd_vy = 0.0
		if self._x_axis is None:
			self._vx = self._vy = 0.0
			return
		if self._io is not None:
			self._io.clear()  # Why: an unsent velocity must not follow the stop
		_stop(self._x_axis)
		_stop(self._y_axis)

	def api_log(self) -> list[ApiCall]:
		return list(self._log)[:8]

	@property
	def backend(self) -> str:
		# Why: HUD must show firmware vs the in-memory stub used by unit tests.
		return "hardware" if self._x_axis is not None else "stub"

	def _note(self, name: str, detail: str) -> None:
		self.calls.append(name)
		self._log.appendleft(ApiCall(0.0, name, detail, self.last_rtt_ms))

	def _clip(self, x_mm: float, y_mm: float) -> tuple[float, float]:
		s = self.settings
		return clip_xy(x_mm, y_mm, s.x_min, s.x_max, s.y_min, s.y_max)

	def _same_vel_cmd(self, vx: float, vy: float) -> bool:
		# Why: identical 50 Hz repeats still take two serial RTTs on X-MCC.
		return abs(vx - self._cmd_vx) < 0.5 and abs(vy - self._cmd_vy) < 0.5

	def _cap_vel(self, vx: float, vy: float) -> tuple[float, float]:
		s = self.settings
		cap = s.max_speed_mm_s
		spd = (vx * vx + vy * vy) ** 0.5
		if spd > cap and spd > 1e-6:
			k = cap / spd
			vx, vy = vx * k, vy * k
		if self._x_axis is None:
			return vx, vy
		x_mm, y_mm = self.get_xy()
		if x_mm <= s.x_min and vx < 0:
			vx = 0.0
		if x_mm >= s.x_max and vx > 0:
			vx = 0.0
		if y_mm <= s.y_min and vy < 0:
			vy = 0.0
		if y_mm >= s.y_max and vy > 0:
			vy = 0.0
		return vx, vy

	def _open_serial(self) -> None:
		Connection, Units = load_zml()
		self._units = Units
		ports = serial_candidates(self.settings.port)
		if not ports:
			raise RuntimeError("no serial port for Zaber (set ZABER_PORT)")
		last_err: Exception | None = None
		for port in ports:
			try:
				self._connect_port(Connection, port)
				return
			except Exception as exc:
				last_err = exc
		raise RuntimeError(f"Zaber detect failed: {last_err}") from last_err

	def _connect_port(self, Connection, port: str) -> None:
		warn_latency_timer(port)
		conn = Connection.open_serial_port(port)
		devices = conn.detect_devices()
		if not devices:
			conn.close()
			raise RuntimeError(f"no Zaber devices on {port}")
		idx = min(self.settings.device_index, len(devices) - 1)
		device = devices[idx]
		self._conn = conn
		self._x_axis, self._y_axis = _bind_axes(device, self.settings)
		self.settings.port = port
		self.connected = True
		self._apply_device_limits()
		self._refresh(force=True)
		self._start_io()

	def _home_hardware(self) -> None:
		if not _is_homed(self._x_axis):
			self._x_axis.home()
		if not _is_homed(self._y_axis):
			self._y_axis.home()
		self.homed = True
		self._apply_device_limits()
		x_mm, y_mm = self._reachable_home()
		self.move_absolute(x_mm, y_mm, wait_until_idle=True)

	def _reachable_home(self) -> tuple[float, float]:
		s = self.settings
		if s.x_min <= s.home_x_mm <= s.x_max and s.y_min <= s.home_y_mm <= s.y_max:
			return s.home_x_mm, s.home_y_mm
		# Why: sim.json spawn is Ace FOV center (~1 m); X-MCC travel is smaller.
		return (s.x_min + s.x_max) * 0.5, (s.y_min + s.y_max) * 0.5

	def _apply_device_limits(self) -> None:
		if self._x_axis is None or self._y_axis is None:
			return
		s = self.settings
		s.x_min, s.x_max = _travel_mm(self._x_axis, self._units, s.x_min, s.x_max)
		s.y_min, s.y_max = _travel_mm(self._y_axis, self._units, s.y_min, s.y_max)
		vx = _maxspeed_mm_s(self._x_axis, self._units, s.max_speed_mm_s)
		vy = _maxspeed_mm_s(self._y_axis, self._units, s.max_speed_mm_s)
		# Why: a 0 or native-unit maxspeed read capped every move_velocity to 0.
		for cand in (vx, vy):
			if cand > 10.0:
				s.max_speed_mm_s = min(s.max_speed_mm_s, cand)

	def _move_abs_hw(
		self, x_mm: float, y_mm: float, speed: float, accel: float, wait: bool
	) -> None:
		units = self._units
		kw = _move_kw(units, speed, accel, self.settings.max_speed_mm_s)
		if units is not None:
			self._x_axis.move_absolute(x_mm, units.LENGTH_MILLIMETRES, **kw)
			self._y_axis.move_absolute(y_mm, units.LENGTH_MILLIMETRES, **kw)
		else:
			self._x_axis.move_absolute(x_mm, **kw)
			self._y_axis.move_absolute(y_mm, **kw)
		if wait:
			_wait(self._x_axis)
			_wait(self._y_axis)
			self._vx = self._vy = 0.0
		self._refresh(force=True)

	def _sync_io(self) -> None:
		"""Read the encoders now and hand the worker that state. Why: after homing or a
		waited move the caller expects get_xy to be current, not one poll behind."""
		if self._io is None:
			return
		x, y = _position(self._x_axis, self._units), _position(self._y_axis, self._units)
		self._io.state = (x, y, 0.0, 0.0, time.monotonic())
		self._x, self._y, self._vx, self._vy = x, y, 0.0, 0.0

	def _note_loud(self, kind: str, detail: str) -> None:
		"""Note it and print it: which way positions are read matters for latency."""
		self._note(kind, detail)
		print(f"zaber: {kind} ({detail})")

	def _start_io(self) -> None:
		if not self.settings.io_thread or self._io is not None or self._conn is None:
			return
		xa, ya, u = self._x_axis, self._y_axis, self._units
		io = GantryIo(lambda: _position(xa, u), lambda: _position(ya, u), self._move_vel_hw,
			lambda exc: self._note("io_error", str(exc)[:80]), _async_ops(xa, ya, u, self._note_loud))
		io.state = (self._x, self._y, 0.0, 0.0, time.monotonic())
		io.start()
		self._io = io

	def _move_vel_hw(self, vx: float, vy: float, ax: float = 0.0, ay: float = 0.0) -> None:
		# Why: lockstep signatures differ; a throw used to kill the web hunt loop.
		try:
			_axis_move_vel(self._x_axis, vx, self._units, ax)
			_axis_move_vel(self._y_axis, vy, self._units, ay)
		except Exception as exc:
			self._note("move_velocity_error", str(exc)[:80])

	def _refresh(self, force: bool = False) -> None:
		if self._x_axis is None:
			return
		if self._io is not None:
			x, y, vx, vy, _ = self._io.state
			self._x, self._y, self._vx, self._vy = x, y, vx, vy
			self.last_rtt_ms = self._io.rtt_ms
			return
		now = time.monotonic()
		if not force and (now - self._last_poll_s) < self.settings.poll_min_s:
			return
		t0 = time.perf_counter()
		x_mm = _position(self._x_axis, self._units)
		y_mm = _position(self._y_axis, self._units)
		self.last_rtt_ms = (time.perf_counter() - t0) * 1e3
		if self._prev_poll_s > 0:
			dt = now - self._prev_poll_s
			if dt > 1e-4:
				self._vx = (x_mm - self._x) / dt
				self._vy = (y_mm - self._y) / dt
		self._x, self._y = x_mm, y_mm
		self._last_poll_s = now
		self._prev_poll_s = now


def _bind_axes(device, settings: HardwareSettings) -> tuple[object, object]:
	group = settings.lockstep_group
	if group <= 0:
		group = _first_enabled_lockstep(device)
		if group > 0:
			settings.lockstep_group = group
	if group > 0:
		x_ax = device.get_lockstep(group)
		y_idx = _y_axis_for_lockstep(device, x_ax, settings.y_axis)
		settings.y_axis = y_idx
		return x_ax, device.get_axis(y_idx)
	return device.get_axis(settings.x_axis), device.get_axis(settings.y_axis)


def _first_enabled_lockstep(device) -> int:
	for i in range(1, 4):
		try:
			ls = device.get_lockstep(i)
			if bool(ls.is_enabled()):
				return i
		except Exception:
			continue
	return 0


def _y_axis_for_lockstep(device, lockstep, y_idx: int) -> int:
	# Why: XXY lockstep 1 is axes 1+2; commanding axis 2 as Y is LOCKSTEP/BADDATA.
	nums: set[int] = set()
	get_nums = getattr(lockstep, "get_axis_numbers", None)
	if callable(get_nums):
		try:
			nums = {int(n) for n in get_nums()}
		except Exception:
			nums = set()
	if y_idx not in nums:
		return y_idx
	count = int(getattr(device, "axis_count", 3) or 3)
	for i in range(1, count + 1):
		if i in nums:
			continue
		try:
			device.get_axis(i)
			return i
		except Exception:
			continue
	return y_idx


def _travel_mm(axis, units, dmin: float, dmax: float) -> tuple[float, float]:
	lo = _setting(axis, "limit.min", units, "LENGTH_MILLIMETRES", dmin)
	hi = _setting(axis, "limit.max", units, "LENGTH_MILLIMETRES", dmax)
	if hi <= lo:
		return dmin, dmax
	return lo, hi


def _maxspeed_mm_s(axis, units, default: float) -> float:
	return _setting(axis, "maxspeed", units, "VELOCITY_MILLIMETRES_PER_SECOND", default)


def _setting(axis, name: str, units, unit_attr: str, default: float) -> float:
	src = _settings_axis(axis)
	get = getattr(getattr(src, "settings", None), "get", None)
	if not callable(get):
		return default
	try:
		if units is not None:
			return float(get(name, getattr(units, unit_attr)))
		return float(get(name))
	except Exception:
		return default


def _settings_axis(axis):
	# Why: lockstep has no settings bag; read the first member axis.
	get_nums = getattr(axis, "get_axis_numbers", None)
	device = getattr(axis, "device", None)
	get_axis = getattr(device, "get_axis", None)
	if not callable(get_nums) or not callable(get_axis):
		return axis
	try:
		return get_axis(int(get_nums()[0]))
	except Exception:
		return axis


def _move_kw(units, speed: float, accel: float, cap_mm_s: float) -> dict:
	# Why: omits default 1400 mm/s — that packed as 326224 native and got BADDATA.
	kw: dict = {"wait_until_idle": False}
	if units is None:
		return kw
	if speed > 0:
		kw["velocity"] = min(speed, cap_mm_s)
		kw["velocity_unit"] = units.VELOCITY_MILLIMETRES_PER_SECOND
	if accel > 0:
		kw["acceleration"] = accel
		kw["acceleration_unit"] = units.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED
	return kw


def latency_timer_ms(port: str) -> int | None:
	"""The FTDI latency timer for a /dev/ttyUSBn port, or None where there is none."""
	from pathlib import Path

	f = Path("/sys/bus/usb-serial/devices") / Path(port).name / "latency_timer"
	try:
		return int(f.read_text().strip())
	except (OSError, ValueError):
		return None


def warn_latency_timer(port: str) -> None:
	"""Why: at the default 16 ms every round trip waits for the timer; the rig loop ran
	at 14 fps instead of 169 (4 Dec 2026). The value resets on reboot and replug."""
	ms = latency_timer_ms(port)
	if ms is not None and ms > 1:
		name = _port_name(port)
		print(f"WARNING: {port} latency_timer is {ms} ms (want 1): Zaber replies are held up to "
			f"{ms} ms each and the chase loop slows to a crawl. Fix now:\n"
			f"  echo 1 | sudo tee /sys/bus/usb-serial/devices/{name}/latency_timer\n"
			"  or for good: sudo cp config/udev/99-ftdi-low-latency.rules /etc/udev/rules.d/ "
			"&& sudo udevadm control --reload-rules && sudo udevadm trigger")


def _port_name(port: str) -> str:
	from pathlib import Path

	return Path(port).name


def split_accel(dvx: float, dvy: float, a_max: float) -> tuple[float, float]:
	"""Per-axis accelerations that change the velocity along a straight line at a_max overall.

	Why: each axis used its own full acceleration, so a diagonal start or reversal pushed the
	toy at up to √2 × the 4.3 m/s² the magnet was tested to hold, and the toy came off
	(rig, 3 Dec 2026). Splitting by each axis's share of the change keeps the total at a_max.
	"""
	dv = math.hypot(dvx, dvy)
	if a_max <= 0.0 or dv < 1e-6:
		return 0.0, 0.0
	floor = 0.02 * a_max  # Why: 0 would mean "use the controller default" (full accel)
	return max(floor, a_max * abs(dvx) / dv), max(floor, a_max * abs(dvy) / dv)


def _axis_move_vel(axis, vel: float, units, accel: float = 0.0) -> None:
	# Why: Lockstep.move_velocity often has no unit/wait kwargs (TypeError).
	if units is not None and accel > 0.0:
		try:
			axis.move_velocity(vel, units.VELOCITY_MILLIMETRES_PER_SECOND, accel,
				units.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED)
			return
		except TypeError:
			pass
	if units is not None:
		try:
			axis.move_velocity(
				vel, units.VELOCITY_MILLIMETRES_PER_SECOND, wait_until_idle=False
			)
			return
		except TypeError:
			pass
		try:
			axis.move_velocity(vel, units.VELOCITY_MILLIMETRES_PER_SECOND)
			return
		except TypeError:
			pass
	try:
		axis.move_velocity(vel, wait_until_idle=False)
	except TypeError:
		axis.move_velocity(vel)


def _async_ops(xa, ya, units, note=None):
	"""Coroutine functions for GantryIo's pipelined mode, or None if this zaber_motion (or a
	test double) has no *_async calls. Reads both positions with one controller request when
	that is possible and agrees with the per-axis reads (_one_request_read)."""
	if units is None or not all(hasattr(a, n) for a in (xa, ya) for n in ("get_position_async", "move_velocity_async")):
		return None
	mm, mm_s, mm_s2 = units.LENGTH_MILLIMETRES, units.VELOCITY_MILLIMETRES_PER_SECOND, \
		units.ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED

	def send(axis):
		async def go(v: float, a: float) -> None:
			if a > 0.0:
				await axis.move_velocity_async(v, mm_s, a, mm_s2)
			else:
				await axis.move_velocity_async(v, mm_s)
		return go

	read = _one_request_read(xa, ya, units, note)
	if read is None:
		async def read():
			return tuple(await asyncio.gather(xa.get_position_async(mm), ya.get_position_async(mm)))
	return {"read": read, "send_x": send(xa), "send_y": send(ya)}


ONE_REQUEST_TOL_MM = 0.5


def _one_request_read(xa, ya, units, note=None):
	"""A coroutine function returning (x, y) mm from ONE 'get pos' to the whole controller,
	or None to fall back to one request per axis.

	Why: the X-MCC answers requests one at a time, so two position reads per pass cost two
	round trips (rig, 4 Dec 2026: ~34 ms a pass). The controller reports every axis's
	position in a single reply. Checked once against the per-axis reads before use, because
	the X axis is a lockstep pair and the native-unit scale comes from the axis settings.
	"""
	try:
		dev = getattr(xa, "device", None)
		get_all = getattr(getattr(dev, "settings", None), "get_from_all_axes_async", None)
		get_all_sync = getattr(getattr(dev, "settings", None), "get_from_all_axes", None)
		ydev = getattr(ya, "device", None)
		# Why compare addresses: zaber_motion hands out a new Device object on each access.
		if dev is None or get_all is None or get_all_sync is None or ydev is None \
				or getattr(ydev, "device_address", None) != getattr(dev, "device_address", None):
			return None
		xn, yn = _primary_axis_number(xa), int(ya.axis_number)
		mm = units.LENGTH_MILLIMETRES
		sx = _settings_axis(xa).settings.convert_from_native_units("pos", 1.0e6, mm) / 1.0e6
		sy = ya.settings.convert_from_native_units("pos", 1.0e6, mm) / 1.0e6
		raw = get_all_sync("pos")
		x1, y1 = float(raw[xn - 1]) * sx, float(raw[yn - 1]) * sy
		x0, y0 = float(xa.get_position(mm)), float(ya.get_position(mm))
		if abs(x1 - x0) > ONE_REQUEST_TOL_MM or abs(y1 - y0) > ONE_REQUEST_TOL_MM:
			if note:
				note("one_request_read_off", f"x {x1:.2f}/{x0:.2f} y {y1:.2f}/{y0:.2f} mm")
			return None
	except Exception as exc:  # noqa: BLE001 — any doubt: keep the per-axis reads
		if note:
			note("one_request_read_unavailable", str(exc)[:80])
		return None

	async def read():
		vals = await get_all("pos")
		return float(vals[xn - 1]) * sx, float(vals[yn - 1]) * sy

	if note:
		note("one_request_read", f"axes {xn},{yn}")
	return read


def _primary_axis_number(axis) -> int:
	get_nums = getattr(axis, "get_axis_numbers", None)
	if callable(get_nums):
		return int(get_nums()[0])
	return int(axis.axis_number)


def _position(axis, units) -> float:
	if units is None:
		return float(axis.get_position())
	return float(axis.get_position(units.LENGTH_MILLIMETRES))


def _is_homed(axis) -> bool:
	fn = getattr(axis, "is_homed", None)
	return bool(fn()) if callable(fn) else False


def _busy(axis) -> bool:
	fn = getattr(axis, "is_busy", None)
	return bool(fn()) if callable(fn) else False


def _stop(axis) -> None:
	if axis is None:
		return
	try:
		axis.stop(wait_until_idle=False)
	except TypeError:
		axis.stop()


def _wait(axis) -> None:
	fn = getattr(axis, "wait_until_idle", None)
	if callable(fn):
		fn()
