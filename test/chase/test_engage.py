"""Engagement chase policy: measured-limit maths, evasion direction, planned wins, and a
harness run against a modelled kit with the rig's delays."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from characterize.profile import load_profile
from chase.engage import EngageConfig, EngagePolicy, escape_room_mm, safe_gap_mm
from simulation.adversary import TRAVEL, ChaseRun, FerretModel, Timing
from vision.tracking_frame import TrackingFrame, TrackingQuality, TrackState, TrialPhase

# Worst-case kit, measured loop delay and X-MCC acceleration (numbers from this rig).
CFG = EngageConfig(capture_mm=155.6, lunge_mm=435.4, ferret_accel_mm_s2=10500.0, ferret_peak_mm_s=1623.4,
	ferret_cruise_mm_s=775.5, loop_delay_s=0.048, toy_error_mm=9.45, gantry_accel_mm_s2=4291.5,
	gantry_speed_mm_s=1400.0, seed=1)
TIMING = Timing(frame_age_s=0.0108, motion_onset_s=0.0231, toy_lag_s=0.0145, control_period_s=0.02,
	gantry_accel_mm_s2=4291.5, gantry_speed_mm_s=1400.0)


def _frame(t, f, fv, p, pv=(0.0, 0.0)):
	def st(x, y, vx, vy):
		sp = math.hypot(vx, vy)
		return TrackState(x, y, sp, math.degrees(math.atan2(-vy, vx)) if sp > 1 else 0.0, True)
	return TrackingFrame(host_time_ns=int(t * 1e9), ferret=st(*f, *fv), prey=st(*p, *pv),
		quality=TrackingQuality(1.0, 1.0), trial_phase=TrialPhase.running)


def test_safe_gap_from_measured_limits():
	# Hand check: a lunge gains ~245 mm on a toy leaving 48 ms late at 4.3 m/s².
	assert safe_gap_mm(CFG) == pytest.approx(155.6 + 245 + 9.45, abs=10)
	assert escape_room_mm(CFG) == pytest.approx(190, abs=10)
	slower = replace(CFG, gantry_accel_mm_s2=2500.0)
	assert safe_gap_mm(slower) > safe_gap_mm(CFG) + 50


def test_charge_in_open_space_flees_away_not_toward():
	pol = EngagePolicy(CFG)
	# Ferret charging from the left, still beyond its lunge distance from the toy.
	d = pol(_frame(1.0, (70.0, 440.0), (900.0, 0.0), (560.0, 440.0)), None, 0, 0, TRAVEL)
	assert d.reason == "evade"
	assert d.target_vx_mm_s >= 0  # never back toward the ferret
	assert math.hypot(d.target_vx_mm_s, d.target_vy_mm_s) > 500
	assert math.hypot(d.target_vx_mm_s, d.target_vy_mm_s) > 500


def test_far_ferret_is_lured():
	pol = EngagePolicy(CFG)
	d = pol(_frame(1.0, (100.0, 100.0), (0.0, 0.0), (700.0, 780.0)), None, 0, 0, TRAVEL)
	assert d.reason == "lure"
	assert d.target_vx_mm_s < 0 and d.target_vy_mm_s < 0  # come closer


def test_planned_win_after_enough_approaches():
	pol = EngagePolicy(CFG)
	pol.next_win = 2
	t = 0.0
	for _ in range(2):  # two separate approaches into the play zone, each closing 150 mm
		t += 0.5
		pol(_frame(t, (200.0, 440.0), (400.0, 0.0), (900.0, 440.0)), None, 0, 0, TRAVEL)
		t += 0.4
		pol(_frame(t, (350.0, 440.0), (400.0, 0.0), (900.0, 440.0)), None, 0, 0, TRAVEL)
		t += 0.5
		pol(_frame(t, (200.0, 440.0), (-400.0, 0.0), (900.0, 440.0)), None, 0, 0, TRAVEL)
	assert pol.approaches == 2
	d = pol(_frame(t + 0.5, (300.0, 440.0), (400.0, 0.0), (700.0, 440.0)), None, 0, 0, TRAVEL)
	assert d.reason == "yield"
	# Ferret within 2 × clearance: the toy has stopped to let it win.
	assert math.hypot(d.target_vx_mm_s, d.target_vy_mm_s) == pytest.approx(0.0)


def test_young_kit_rarely_catches_unplanned_but_keeps_lunging():
	# P30–35 kit chasing relentlessly for a minute with the measured delays.
	fp = load_profile(age_pnd=32)
	fm = FerretModel(fp.max_speed_mm_s, fp.peak_speed_mm_s, fp.max_accel_mm_s2, fp.lunge_distance_mm,
		fp.capture_radius_mm)
	cfg = replace(CFG, capture_mm=fp.capture_radius_mm, lunge_mm=fp.lunge_distance_mm,
		ferret_accel_mm_s2=fp.max_accel_mm_s2, ferret_peak_mm_s=fp.peak_speed_mm_s,
		ferret_cruise_mm_s=fp.max_speed_mm_s, loop_delay_s=0.058)
	r = ChaseRun(EngagePolicy(cfg), fm, TIMING, "pursuit", seed=1).run(60.0)
	assert r.catches_per_min <= 2.0
	assert r.wins >= 1  # planned wins happen
	assert r.lunges >= 20  # the ferret stays engaged
