from sphero.calibration import MIN_ROLL_UNITS, Calibration
from sphero.wall_learn import WallLearner


def _cal(table):
	return Calibration("SM-1", "mini", 0.0, 1, table, max(v for _, v in table), None, None, 0.0)


def test_slow_speeds_never_below_roll_floor():
	cal = _cal([(30, 120.0), (60, 300.0), (100, 520.0)])
	assert cal.units_for(10.0) == MIN_ROLL_UNITS
	assert cal.units_for(0.0) == 0
	assert cal.units_for(300.0) == 60


def test_floor_capped_by_single_quick_level():
	cal = _cal([(20, 90.0)])
	assert cal.units_for(5.0) == 20


def test_first_stall_moves_the_wall_in_and_backs_off():
	wl = WallLearner((0.0, 0.0, 1000.0, 800.0))
	assert wl.stalled(1.0, 900.0, 400.0, 0.0)  # heading +x, pinned at x=900
	assert wl.box == (0.0, 0.0, 900.0, 800.0)
	assert wl.backing_off(1.3) and not wl.backing_off(1.7)
	assert 170.0 < wl.backoff_course(900.0, 400.0) % 360 < 190.0  # back toward the centre


def test_repeat_stall_at_same_spot_blames_tracker():
	wl = WallLearner((0.0, 0.0, 1000.0, 800.0))
	assert wl.stalled(1.0, 900.0, 400.0, 0.0)
	assert not wl.stalled(2.0, 905.0, 405.0, 0.0)
	assert wl.stalled(5.0, 300.0, 790.0, 90.0)  # elsewhere, later: a new wall (+y edge)
	assert wl.box[3] == 790.0


def test_never_shrinks_below_min_side():
	wl = WallLearner((0.0, 0.0, 1000.0, 800.0))
	assert not wl.stalled(1.0, 100.0, 400.0, 0.0)


def test_rig_calibration_of_3_dec_is_rejected():
	from sphero.calibration import calibration_problems
	bad = Calibration("SM-6399", "mini", 188.5, 1, [(60, 89.8), (100, 2.9)], 89.8, 658.0, 0.35, 42.8)
	assert len(calibration_problems(bad, True)) == 3
	good = Calibration("SM-6399", "mini", 10.0, 1, [(30, 120.0), (60, 300.0), (100, 520.0)], 520.0, 1500.0, 0.1, 4.0)
	assert calibration_problems(good, True) == []


def test_mid_floor_stall_is_not_a_wall():
	wl = WallLearner((101.0, 101.0, 1040.5, 836.1))
	assert not wl.stalled(1.0, 589.8, 512.9, 0.0)  # run 3's false wall
	assert wl.box == (101.0, 101.0, 1040.5, 836.1)



def test_diagonal_stall_moves_only_the_near_edge() -> None:
	"""Rig trial 10 Dec 2026: right wall, heading down-right, ball at mid height."""
	from sphero.wall_learn import _pull_edge

	box = (101.0, 101.0, 1040.5, 836.1)
	new = _pull_edge(box, 976.8, 500.3, 40.0)
	assert new is not None and new[2] == 976.8 and new[3] == 836.1  # bottom edge untouched
	corner = _pull_edge(box, 1000.0, 800.0, 45.0)
	assert corner == (101.0, 101.0, 1000.0, 800.0)
