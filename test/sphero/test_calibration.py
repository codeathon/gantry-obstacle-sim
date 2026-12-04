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
