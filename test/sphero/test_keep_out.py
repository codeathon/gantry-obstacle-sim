"""Keep-out disc round the parked gantry magnet."""

import math

import pytest

from sphero.keep_out import EDGE_MM, KeepOut, corner_keep_out


def test_corner_zone_sits_on_the_named_corner() -> None:
	walls = (100.0, 100.0, 1000.0, 800.0)
	assert (corner_keep_out(walls, "br").x, corner_keep_out(walls, "br").y) == (1000.0, 800.0)
	assert (corner_keep_out(walls, "tl").x, corner_keep_out(walls, "tl").y) == (100.0, 100.0)
	assert corner_keep_out(walls, "none") is None
	with pytest.raises(ValueError):
		corner_keep_out(walls, "middle")


def test_motion_into_the_disc_is_removed_and_along_or_away_is_kept() -> None:
	k = KeepOut(1000.0, 800.0, 150.0)
	near = (1000.0 - 150.0 - EDGE_MM / 2, 800.0)  # just left of the disc
	c, v = k.filter(near, 0.0, 300.0)  # straight at it
	assert v == pytest.approx(0.0, abs=1e-6)
	c, v = k.filter(near, 45.0, 300.0)  # partly at it: only the sideways part is left
	assert v == pytest.approx(300.0 * math.sin(math.radians(45)), rel=1e-3)
	assert k.filter(near, 180.0, 300.0) == (180.0, 300.0)  # away: untouched
	assert k.filter((500.0, 400.0), 30.0, 300.0) == (30.0, 300.0)  # far: untouched
	c, v = k.filter((960.0, 780.0), 0.0, 50.0)  # inside: drive straight out
	assert v >= 150.0 and abs(((c - math.degrees(math.atan2(-20, -40))) + 180) % 360 - 180) < 1.0
