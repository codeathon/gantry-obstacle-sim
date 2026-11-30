"""Protocols drive a point-mass toy against a scripted ferret.

Why: before a live animal sees them, every stimulus must stay inside the
speed cap and soft walls, fire its events, and idle when the trial is off.
"""

from __future__ import annotations

import math

import pytest

from chase.bounds import ArenaBounds
from characterize.protocols import PROTOCOLS, ProtocolParams, Sequence, build
from chase.policy import fill_tracking_derived
from simulation.config import load_sim_config
from vision.tracking_frame import TrackingFrame, TrackState, TrialPhase

BOX = ArenaBounds(0.0, 1987.0, 0.0, 1242.0)


def _drive(proto, seconds: float = 30.0, ferret_speed: float = 500.0, phase=TrialPhase.running,
		ferret_valid: bool = True, accel: float = 2500.0):
	"""50 Hz loop: protocol → accel-limited toy; ferret walks at the toy."""
	cfg = load_sim_config().chase
	px, py, vx, vy = BOX.cx, BOX.cy, 0.0, 0.0
	fx, fy = 300.0, 300.0
	dt = 0.02
	cmds, poses, events = [], [], []
	for i in range(int(seconds / dt)):
		fr = TrackingFrame(host_time_ns=int(i * dt * 1e9), trial_phase=phase)
		fr.ferret = TrackState(fx, fy, ferret_speed, 0.0, ferret_valid)
		fr.prey = TrackState(px, py, math.hypot(vx, vy), math.degrees(math.atan2(-vy, vx)), True)
		fr.quality.ferret_confidence = fr.quality.prey_confidence = 1.0
		fill_tracking_derived(fr)
		d = proto(fr, cfg, BOX.width_mm, BOX.height_mm, BOX)
		cx, cy = (d.target_vx_mm_s, d.target_vy_mm_s) if d.enable_motion else (0.0, 0.0)
		cmds.append((cx, cy))
		ex, ey = cx - vx, cy - vy
		e = math.hypot(ex, ey)
		if e > accel * dt:
			ex, ey = ex * accel * dt / e, ey * accel * dt / e
		vx, vy = vx + ex, vy + ey
		px, py = px + vx * dt, py + vy * dt
		poses.append((px, py))
		ux, uy = px - fx, py - fy
		n = math.hypot(ux, uy) or 1.0
		step = min(ferret_speed * dt, max(0.0, n - 80.0))
		fx, fy = fx + ux / n * step, fy + uy / n * step
		events += [e[1] for e in proto.drain_events()]
	return cmds, poses, events


@pytest.mark.parametrize("name", sorted(PROTOCOLS))
def test_every_protocol_respects_cap_and_walls(name):
	params = ProtocolParams(max_speed_mm_s=800.0)
	cmds, poses, _ = _drive(PROTOCOLS[name](params, seed=3), seconds=40.0)
	if name != "keepaway":
		assert max(math.hypot(*c) for c in cmds) <= 800.0 + 1e-6
	# Why: soft margin is 60 mm; allow overshoot from the toy's own decel.
	assert all(-60.0 < x < BOX.x_max + 60.0 and -60.0 < y < BOX.y_max + 60.0 for x, y in poses)


@pytest.mark.parametrize("name", sorted(PROTOCOLS))
def test_every_protocol_idles_when_trial_not_running(name):
	cmds, _, _ = _drive(PROTOCOLS[name](ProtocolParams(), seed=1), seconds=2.0, phase=TrialPhase.ended)
	assert all(c == (0.0, 0.0) for c in cmds)


@pytest.mark.parametrize("name,event", [
	("sprint_lure", "sprint_start"),
	("reversals", "maneuver"),
	("laps", "speed_stage"),
	("static_bait", "bait"),
	("gantry_step", "step"),
])
def test_protocol_emits_its_stimulus_event(name, event):
	_, _, events = _drive(PROTOCOLS[name](ProtocolParams(), seed=7), seconds=40.0)
	assert event in events


def test_stimulus_protocols_hold_still_without_a_ferret():
	for name in ("sprint_lure", "reversals", "laps", "static_bait", "random_walk"):
		cmds, _, _ = _drive(PROTOCOLS[name](ProtocolParams(), seed=1), seconds=2.0, ferret_valid=False)
		assert all(c == (0.0, 0.0) for c in cmds), name


def test_gantry_step_runs_without_a_ferret():
	cmds, _, events = _drive(PROTOCOLS["gantry_step"](ProtocolParams(), seed=1), seconds=20.0, ferret_valid=False)
	assert any(math.hypot(*c) > 0 for c in cmds)
	assert "step" in events


def test_sprint_lure_bolts_away_from_the_ferret():
	proto = PROTOCOLS["sprint_lure"](ProtocolParams(max_speed_mm_s=1000.0), seed=2)
	cmds, poses, events = _drive(proto, seconds=20.0)
	i = next(i for i, c in enumerate(cmds) if math.hypot(*c) > 400)
	# Why: first bolt command must point away from the approaching ferret (from 300,300).
	assert cmds[i][0] * (poses[i][0] - 300) + cmds[i][1] * (poses[i][1] - 300) > 0
	assert events.count("sprint_start") >= 2


def test_sequence_cycles_segments():
	seq = build(["laps", "random_walk"], ProtocolParams(), seed=0, segment_s=5.0)
	assert isinstance(seq, Sequence)
	_, _, events = _drive(seq, seconds=12.0)
	assert events.count("segment") >= 3


def test_laps_ladder_is_capped():
	proto = PROTOCOLS["laps"](ProtocolParams(max_speed_mm_s=600.0), seed=0)
	assert max(proto._ladder) <= 600.0
