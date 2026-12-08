"""Heading/speed calibration recovers a simulated Sphero's random aim and its speed curve."""

from __future__ import annotations

from sphero.calibration import Leg, fit_calibration
from sphero.protocol import caps_for
from sphero.sim import SimulatedSphero


def _legs(ball: SimulatedSphero, units: int, fps: float = 169.0) -> list[Leg]:
	legs, t = [], ball.t  # Why: the ball's clock must keep running across calls
	for h in (0, 90, 180, 270):
		leg = Leg(h, units, t)
		ball.roll(h, units)
		end, next_frame = t + 1.0, t
		while t < end:
			t += 0.001
			ball.step(0.001, t)
			if t >= next_frame:
				next_frame += 1.0 / fps
				leg.samples.append((t, ball.x, ball.y))
		ball.stop()
		for _ in range(800):
			t += 0.001
			ball.step(0.001, t)
		legs.append(leg)
	return legs


def test_fit_recovers_aim_handedness_and_speed() -> None:
	for hand in (1, -1):
		ball = SimulatedSphero(caps_for("mini"), 500.0, 500.0, aim_deg=123.0, handedness=hand, seed=3)
		cal = fit_calibration(_legs(ball, 60) + _legs(ball, 150), "SIM", "Sphero Mini")
		assert abs((cal.heading_zero_deg - 123.0 + 180) % 360 - 180) < 3.0
		assert cal.handedness == hand
		want = ball.units_to_mm_s(150)
		got = dict(cal.speed_table)[150]
		assert abs(got - want) / want < 0.1
		# units_for inverts the table
		assert abs(cal.units_for(got) - 150) <= 2
		# camera course → Sphero heading → camera course round trip
		assert abs(cal.heading_to_course(cal.course_to_heading(40.0)) - 40.0) < 1e-6


def test_speed_table_drops_levels_slower_than_a_lower_one() -> None:
	from sphero.calibration import _rising

	assert _rising([(30, 49.0), (60, 152.0), (100, 341.0), (150, 474.0), (200, 410.0)]) == [
		(30, 49.0), (60, 152.0), (100, 341.0), (150, 474.0)]


def test_commander_learns_the_heading_trim_from_the_camera() -> None:
	import math

	from sphero.calibration import Calibration
	from sphero.command import Commander

	class D:
		def roll(self, h, u): self.h = h
		def stop(self): pass

	cal = Calibration("x", "Sphero Mini", 0.0, 1, [(30, 50.0), (150, 500.0)], 500.0, 500.0, 0.3, 0.0)
	c = Commander(D(), cal)
	off = 12.0  # the ball really runs 12° clockwise of what is sent
	t, course = 0.0, 90.0
	c.drive(t, course, 300.0)
	for k in range(3000):
		t = k * 0.006
		if k % 50 == 0:
			c.drive(t, course + (k % 100) * 0.0, 300.0)
		sent = c._sends[-1][1]
		a = math.radians(sent + off)
		c.observe(t, 300 * math.cos(a), 300 * math.sin(a), 0.35)
	assert abs(c.trim_deg - off) < 1.0
	# And the trim is applied: the heading sent is the course minus the trim.
	c.drive(t + 1.0, 0.0, 300.0)
	assert abs(((c.last.heading - (-c.trim_deg)) + 180) % 360 - 180) < 0.5


def test_stored_heading_trim_starts_the_commander_and_survives_a_reload(tmp_path) -> None:
	from dataclasses import replace

	from sphero.calibration import Calibration, load_calibration, save_calibration
	from sphero.command import Commander

	cal = Calibration("SM-1", "Sphero Mini", 10.0, 1, [(30, 50.0), (150, 500.0)], 500.0, 500.0, 0.3, 5.0)
	p = tmp_path / "cal.json"
	save_calibration(replace(cal, heading_trim_deg=18.5), p)
	back = load_calibration("SM-1", p)
	assert back.heading_trim_deg == 18.5
	assert Commander(object(), back).trim_deg == 18.5
	# Older files without the field still load (trim 0).
	import json

	d = json.loads(p.read_text())
	del d["by_name"]["SM-1"]["heading_trim_deg"]
	p.write_text(json.dumps(d))
	assert load_calibration("SM-1", p).heading_trim_deg == 0.0
