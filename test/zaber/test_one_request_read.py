import asyncio
from types import SimpleNamespace

from zaber.client import _async_ops


class _Units:
	LENGTH_MILLIMETRES = "mm"
	VELOCITY_MILLIMETRES_PER_SECOND = "mm/s"
	ACCELERATION_MILLIMETRES_PER_SECOND_SQUARED = "mm/s2"


MM_PER_NATIVE = 0.000047625  # a plausible microstep size


class _DevSettings:
	def __init__(self, native):
		self.native = native
		self.calls = 0

	def get_from_all_axes(self, name):
		self.calls += 1
		return list(self.native)

	async def get_from_all_axes_async(self, name):
		self.calls += 1
		return list(self.native)


class _AxSettings:
	def convert_from_native_units(self, name, value, unit):
		return value * MM_PER_NATIVE


def _rig(native, x_mm, y_mm):
	dev = SimpleNamespace(device_address=1, settings=_DevSettings(native))
	dev.get_axis = lambda n: SimpleNamespace(settings=_AxSettings())

	async def nope(*a, **k):
		return 0.0

	xa = SimpleNamespace(device=dev, get_axis_numbers=lambda: [1, 2], get_position=lambda u: x_mm,
		get_position_async=nope, move_velocity_async=nope)
	ya = SimpleNamespace(device=SimpleNamespace(device_address=1), axis_number=3, settings=_AxSettings(),
		get_position=lambda u: y_mm, get_position_async=nope, move_velocity_async=nope)
	return dev, xa, ya


def test_one_request_used_when_it_matches_per_axis_reads():
	native = [100.0 / MM_PER_NATIVE, 100.0 / MM_PER_NATIVE, 250.0 / MM_PER_NATIVE]
	dev, xa, ya = _rig(native, 100.0, 250.0)
	notes = []
	ops = _async_ops(xa, ya, _Units, lambda k, v: notes.append(k))
	x, y = asyncio.run(ops["read"]())
	assert abs(x - 100.0) < 1e-6 and abs(y - 250.0) < 1e-6
	assert "one_request_read" in notes and dev.settings.calls == 2  # check + one pass


def test_falls_back_when_one_request_disagrees():
	native = [100.0 / MM_PER_NATIVE, 0.0, 250.0 / MM_PER_NATIVE]
	dev, xa, ya = _rig(native, 140.0, 250.0)  # per-axis X differs by 40 mm
	notes = []
	ops = _async_ops(xa, ya, _Units, lambda k, v: notes.append(k))
	assert "one_request_read_off" in notes
	asyncio.run(ops["read"]())
	assert dev.settings.calls == 1  # only the check; passes use per-axis reads
