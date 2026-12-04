import math

from zaber.client import split_accel


def test_diagonal_start_stays_at_a_max():
	ax, ay = split_accel(1000.0, 1000.0, 4291.5)
	assert math.isclose(math.hypot(ax, ay), 4291.5, rel_tol=1e-6)


def test_single_axis_gets_full_accel_other_axis_floor():
	ax, ay = split_accel(-2000.0, 0.0, 4000.0)
	assert ax == 4000.0 and ay == 0.02 * 4000.0


def test_no_change_no_accel():
	assert split_accel(0.0, 0.0, 4000.0) == (0.0, 0.0)


def test_latency_timer_absent_port_is_none():
	from zaber.client import latency_timer_ms

	assert latency_timer_ms("/dev/ttyNOPE9") is None
