"""Prey mode (the ferret chases the Sphero): rolling-ball model, Sphero policy preset, the
scene tracker, the metrics, and a short end-to-end dry run."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace

import pytest

from characterize.profile import load_profile
from chase.engage import EngageConfig, EngagePolicy
from chase.sphero_prey import PREY_DEFAULTS, SPHERO_LAG_S, sphero_prey_config
from simulation.adversary import ChaseRun, FerretModel, Timing
from vision.tracking_frame import TrackingFrame, TrackingQuality, TrackState, TrialPhase


def _base() -> EngageConfig:
	return EngageConfig(capture_mm=150.0, lunge_mm=400.0, ferret_accel_mm_s2=10000.0, ferret_peak_mm_s=1600.0,
		ferret_cruise_mm_s=700.0, loop_delay_s=0.05, toy_error_mm=10.0, gantry_accel_mm_s2=4000.0,
		gantry_speed_mm_s=1400.0)


def _run(turn: float | None) -> ChaseRun:
	tm = Timing(0.0, 0.0, 0.0, 0.1, 600.0, 650.0, turn_rate_deg_s=turn)
	fm = FerretModel(300.0, 600.0, 3000.0, 300.0, 150.0)
	return ChaseRun(lambda *a, **k: None, fm, tm, "pursuit")


def test_rolling_ball_must_slow_to_reverse() -> None:
	"""A Sphero heading +x told to go −x slows through zero; it cannot flip on the spot."""
	r = _run(720.0)
	r._course, r._speed, r.c[2] = 0.0, 500.0, 500.0
	speeds = []
	for _ in range(300):
		vx, vy = r._roll(-500.0, 0.0, 1e-3)
		speeds.append(math.hypot(vx, vy))
	assert min(speeds) < 400.0  # it had to brake while swinging round
	assert abs(math.degrees(r._course)) == pytest.approx(180.0, abs=1.0)


def test_gantry_model_unchanged_without_turn_rate() -> None:
	r = _run(None)
	r.cmd = (300.0, 0.0)
	r._gantry(0.1)
	assert r.c[2] == pytest.approx(60.0)  # 600 mm/s² × 0.1 s, any direction at once


def test_preset_takes_the_ball_numbers_and_overrides() -> None:
	c = sphero_prey_config(_base(), 500.0, 600.0, tease_band_mm=222.0)
	assert c.loop_delay_s == SPHERO_LAG_S and c.gantry_speed_mm_s == 500.0 and c.gantry_accel_mm_s2 == 600.0
	assert c.evade_speed_mm_s == 500.0 and c.gentle_accel_mm_s2 == 600.0
	assert c.tease_band_mm == 222.0 and c.caught_hold_s == PREY_DEFAULTS["caught_hold_s"]
	assert c.tease_speed_mm_s <= 500.0 and c.lure_speed_mm_s <= 500.0
	# The ferret's numbers are kept.
	assert c.capture_mm == 150.0 and c.lunge_mm == 400.0
	# A slow ball reacting late must keep the ferret further off than the gantry does.
	assert EngagePolicy(c).safe_gap > EngagePolicy(_base()).safe_gap


def _frame(t: float, ferret: tuple, ball: tuple) -> TrackingFrame:
	return TrackingFrame(host_time_ns=int(t * 1e9), ferret=TrackState(*ferret, 0.0, 0.0, True),
		prey=TrackState(*ball, 0.0, 0.0, True), quality=TrackingQuality(1.0, 1.0), trial_phase=TrialPhase.running)


def test_external_catch_holds_the_toy_still() -> None:
	p = EngagePolicy(replace(sphero_prey_config(_base(), 600.0, 600.0, caught_hold_s=3.0), seed=1))
	p(_frame(1.0, (100.0, 100.0), (600.0, 600.0)), None, 0, 0, None)
	p.caught(1.0)
	p.caught(1.1)  # the same catch, reported twice
	assert p.unplanned_catches + p.wins == 1
	d = p(_frame(1.5, (700.0, 600.0), (900.0, 600.0)), None, 0, 0, None)
	assert d.reason == "caught" and d.target_vx_mm_s == 0.0 and d.target_vy_mm_s == 0.0


def _img_frame(img, t: float):
	from basler.types import CameraFrame

	return CameraFrame(frame_index=1, camera_ts_ns=int(t * 1e9), host_time_ns=int(t * 1e9),
		width_px=img.shape[1], height_px=img.shape[0], pixels=img.tobytes(), grab_ok=True)


def _scene(ferret=None, ball=None):
	import numpy as np

	from characterize.synthetic import _ellipse

	img = np.full((300, 400), 120, np.uint8)
	if ferret:
		_ellipse(img, ferret[0], ferret[1], 75.0, 20.0, 0.0, 220)
	if ball:
		_ellipse(img, ball[0], ball[1], 10.5, 10.5, 0.0, 30)
	return img


def test_scene_tracker_finds_ball_and_ferret_and_hides_a_held_ball() -> None:
	pytest.importorskip("cv2")
	from prey_eval.ball_tracker import SceneTracker

	tr = SceneTracker(lambda x, y: (x, y), lambda x, y: (x, y), 1.0, 21.0)
	tr.learn(_img_frame(_scene(), 0.0))
	tr.find_ferret = True
	ball, fer = tr.update_scene(_img_frame(_scene((100, 150), (300, 150)), 0.01))
	assert ball == pytest.approx((300, 150), abs=3) and fer == pytest.approx((100, 150), abs=3)
	# Ball against the ferret's nose: one blob, the ferret has it.
	tr.hold_prior_s = 5.0
	ball, fer = tr.update_scene(_img_frame(_scene((100, 150), (185, 150)), 0.02))
	assert ball is None and fer is not None
	# A ferret standing still for a long time is not learned into the background.
	for k in range(400):
		_, fer = tr.update_scene(_img_frame(_scene((100, 150), (300, 150)), 0.03 + k * 0.006))
	assert fer == pytest.approx((100, 150), abs=3)


def test_prey_metrics_zones_chases_and_contacts() -> None:
	from prey_eval.prey_results import prey_metrics

	rows = []
	for k in range(100):
		g = 300.0 if k < 50 else 300.0 - 4.0 * (k - 49)  # then closes at 400 mm/s to 100 mm
		rows.append({"t_s": k * 0.01, "new_frame": 1, "ball_valid": 1, "ferret_valid": 1, "held": 0,
			"ball_x": 500.0, "ball_y": 0.0, "ferret_x": 500.0 - g, "ferret_y": 0.0, "gap_mm": g, "mode": "tease"})
	m = prey_metrics(rows, {"contacts": {"n": 2}})
	assert m["zones"]["play"] == pytest.approx(0.88, abs=0.03) and m["zones"]["contact"] == pytest.approx(0.12, abs=0.03)
	assert m["contacts"]["n"] == 2
	assert m["chases"]["n"] == 1 and m["chases"]["reached_ball"] == 1


def test_prey_dry_run_end_to_end(tmp_path) -> None:
	from prey_eval.prey_results import prey_run_info, save_prey_run
	from prey_eval.prey_rig import build_prey_dry_rig
	from prey_eval.prey_session import PreyOptions, PreySession
	from prey_eval.rig import RigOptions
	from prey_eval.session import SessionOptions

	fp = load_profile(age_pnd=43)
	fm = FerretModel(fp.max_speed_mm_s, fp.peak_speed_mm_s, fp.max_accel_mm_s2, fp.lunge_distance_mm,
		fp.capture_radius_mm, bout_s=fp.engagement_bout_s, rest_s=fp.engagement_rest_s)
	rig = build_prey_dry_rig(RigOptions(dry_run=True, render_width_px=400, fps=100.0, seed=4), fm)
	opts = SessionOptions([], None, cal_levels=(60, 200), cal_path=tmp_path / "cal.json", seed=4, tick_s=0.002)
	base = replace(_base(), capture_mm=fp.capture_radius_mm, lunge_mm=fp.lunge_distance_mm)
	res = PreySession(rig, opts, PreyOptions(12.0, base)).run()
	assert res.abort is None, res.abort
	args = argparse.Namespace(prey=12.0, seed=4, note="")
	run_dir, m = save_prey_run(tmp_path, prey_run_info(args, res, rig, fp.label), res, rig)
	assert (run_dir / "recording.csv").exists() and json.loads((run_dir / "summary.json").read_text())["zones"]
	# Why no "bumps == 0" (9 Dec 2026): the rig owner dropped that rule for the Sphero
	# (harmless ball; provoke comes to the nose and the ball pushes free when held).
	assert m["contacts"]["n"] >= 1 and m["contacts"]["bumps"] <= m["contacts"]["n"]
	assert m["ferret_seen_share"] > 0.9
	# Loop timing (11 Dec 2026): camera frame numbers and every BLE send are logged.
	lt = m["loop_timing"]
	assert lt["frames_processed"] > 100 and lt["frames_missing"] == 0
	assert (run_dir / "ble_sends.csv").exists() and lt["ble_sends"] > 10
	assert lt["ble_wait_ms"]["p50"] >= 0.0


def test_scene_tracker_splits_dark_ferret_and_bright_ball_by_brightness() -> None:
	"""Rig case (8 Dec 2026 video): sable ferret, white ball. Once learned, a ball against the
	ferret's nose is still found instead of being taken as held."""
	pytest.importorskip("cv2")
	import numpy as np

	from characterize.synthetic import _ellipse
	from prey_eval.ball_tracker import SIGN_FRAMES, SceneTracker

	def scene(ball):
		img = np.full((300, 400), 140, np.uint8)
		_ellipse(img, 100, 150, 75.0, 20.0, 0.0, 40)
		_ellipse(img, ball[0], ball[1], 10.5, 10.5, 0.0, 250)
		return img

	tr = SceneTracker(lambda x, y: (x, y), lambda x, y: (x, y), 1.0, 21.0)
	tr.learn(_img_frame(np.full((300, 400), 140, np.uint8), 0.0))
	tr.find_ferret = True
	for k in range(SIGN_FRAMES + 2):
		tr.update_scene(_img_frame(scene((300, 150)), 0.01 * (k + 1)))
	assert tr.split == -1
	ball, fer = tr.update_scene(_img_frame(scene((185, 150)), 1.0))
	assert ball == pytest.approx((185, 150), abs=3) and fer is not None


def test_contact_episode_touch_push_and_release() -> None:
	"""A ferret nosing a still ball around is one touch episode with push bouts, not a run
	of catches; it ends only once the ferret has stepped back for RELEASE_S."""
	from prey_eval.contact import RELEASE_S, ContactTracker

	c = ContactTracker(150.0)
	t, dt, events = 0.0, 0.01, []
	bx = 500.0
	for k in range(400):  # 4 s: ferret on the ball, pushing it 100 mm/s for 2 s, then resting
		t = k * dt
		pushing = 100 <= k < 300
		bx += 100.0 * dt if pushing else 0.0
		events.append(c.update(t, (bx, 0.0), (100.0, 0.0) if pushing else (0.0, 0.0), (bx - 160.0, 0.0), 0.0, False))
	assert events.count("contact_start") == 1 and c.current is not None
	ep = c.current
	assert ep.kind == "touch" and ep.push_bouts == 1
	assert ep.push_s == pytest.approx(2.0, abs=0.05) and ep.push_mm == pytest.approx(200.0, abs=10.0)
	# Ferret steps back: the episode ends after RELEASE_S, not at once.
	end = None
	for k in range(1, 300):
		e = c.update(t + k * dt, (bx, 0.0), (0.0, 0.0), (bx - 400.0, 0.0), 0.0, False)
		if e == "contact_end":
			end = k * dt
			break
	assert end == pytest.approx(RELEASE_S, abs=0.02)


def test_contact_on_a_rolling_ball_is_a_catch_and_driven_motion_is_no_push() -> None:
	from prey_eval.contact import ContactTracker

	c = ContactTracker(150.0)
	assert c.update(0.0, (500.0, 0.0), (300.0, 0.0), (360.0, 0.0), 300.0, False) == "contact_start"
	assert c.current.kind == "catch" and c.current.toward < 0  # rolling away from the ferret
	# Still coasting from its own drive command: not a push.
	c.update(0.2, (560.0, 0.0), (300.0, 0.0), (420.0, 0.0), 0.0, False)
	assert c.current.push_bouts == 0
	# Hidden in the ferret (frame by frame for 0.5 s): held time, still the same episode.
	c.update(0.99, (560.0, 0.0), (0.0, 0.0), (420.0, 0.0), 0.0, False)
	for k in range(1, 51):
		c.update(0.99 + k * 0.01, None, None, (420.0, 0.0), 0.0, True)
	assert c.current.held_s == pytest.approx(0.5, abs=0.01) and len(c.episodes) == 1


def test_ball_test_dry_run_drives_the_route_and_scores_it(tmp_path) -> None:
	from prey_eval import ball_test as bt
	from prey_eval.prey_results import prey_run_info, save_prey_run
	from prey_eval.prey_rig import build_prey_dry_rig
	from prey_eval.prey_session import PreyOptions, PreySession
	from prey_eval.rig import RigOptions
	from prey_eval.session import SessionOptions

	fp = load_profile(age_pnd=43)
	fm = FerretModel(fp.max_speed_mm_s, fp.peak_speed_mm_s, fp.max_accel_mm_s2, fp.lunge_distance_mm, fp.capture_radius_mm)
	rig = build_prey_dry_rig(RigOptions(dry_run=True, render_width_px=400, fps=60.0, seed=5), fm)
	opts = SessionOptions([], None, cal_levels=(60, 200), cal_path=tmp_path / "cal.json", seed=5, tick_s=0.004)
	bt.LAP_SPEEDS = (300.0,)  # one lap keeps the test short
	try:
		res = PreySession(rig, opts, PreyOptions(0.0, _base(), ball_test=True, out_dir=tmp_path)).run()
	finally:
		bt.LAP_SPEEDS = (150.0, 300.0, 450.0)
	assert res.abort is None, res.abort
	b = res.meta["ball_test"]
	assert b["detection_share"] > 0.95
	lap = b["laps"][0]
	assert lap["arrived"] == lap["legs"] == len(bt.route((0, 0, 1000, 1000))) - 1
	assert lap["cross_track_p95_mm"] < 60.0
	assert (tmp_path / "ball_test_map.png").exists()
	args = argparse.Namespace(prey=0.0, seed=5, note="")
	_, m = save_prey_run(tmp_path, prey_run_info(args, res, rig, fp.label), res, rig)
	assert m["ball_test"]["legs"]


@pytest.mark.parametrize("pause", [True, False])
def test_contact_pause_can_be_switched_off(tmp_path, pause) -> None:
	from prey_eval.prey_rig import build_prey_dry_rig
	from prey_eval.prey_session import PreyOptions, PreySession
	from prey_eval.rig import RigOptions
	from prey_eval.session import SessionOptions

	fp = load_profile(age_pnd=43)
	fm = FerretModel(fp.max_speed_mm_s, fp.peak_speed_mm_s, fp.max_accel_mm_s2, fp.lunge_distance_mm,
		fp.capture_radius_mm, bout_s=fp.engagement_bout_s, rest_s=fp.engagement_rest_s)
	rig = build_prey_dry_rig(RigOptions(dry_run=True, render_width_px=400, fps=100.0, seed=4), fm)
	opts = SessionOptions([], None, cal_levels=(60, 200), cal_path=tmp_path / "cal.json", seed=4, tick_s=0.002)
	base = replace(_base(), capture_mm=fp.capture_radius_mm, lunge_mm=fp.lunge_distance_mm)
	s = PreySession(rig, opts, PreyOptions(15.0, base, contact_pause=pause))
	res = s.run()
	assert res.abort is None, res.abort
	in_contact = [r for r in res.rows if r.get("contact") == 1 and r.get("new_frame")]
	driven = [r for r in in_contact if r.get("mode") not in ("", None)]
	# With the pause the policy is never asked during contact; without it, it is.
	assert (len(driven) == 0) == pause


# ---- orbit style (9 Dec 2026, copied from the phone-driven video)

def _orbit_policy(**kw) -> EngagePolicy:
	kw.setdefault("style", "orbit")
	p = EngagePolicy(replace(sphero_prey_config(_base(), 650.0, 600.0, **kw), seed=3))
	p.mode = "orbit"
	return p


def _sc(px, py, fx, fy, fvx=0.0, fvy=0.0, t=1.0):
	from chase.engage import _Scene

	g = math.hypot(px - fx, py - fy)
	return _Scene(t, px, py, 0.0, 0.0, fx, fy, fvx, fvy, g, g, 0.0)


def test_orbit_is_the_default_and_classic_is_kept() -> None:
	assert sphero_prey_config(_base(), 650.0, 600.0).lure_chase  # default style since 10 Dec 2026
	assert sphero_prey_config(_base(), 650.0, 600.0, style="orbit").orbit_radius_mm == 260.0
	assert sphero_prey_config(_base(), 650.0, 600.0, style="orbit").yield_max_s == 2.0
	assert sphero_prey_config(_base(), 650.0, 600.0, style="classic").yield_max_s == 4.0
	assert sphero_prey_config(_base(), 650.0, 600.0, style="classic").orbit_radius_mm is None
	with pytest.raises(ValueError):
		sphero_prey_config(_base(), 650.0, 600.0, style="loops")


def test_orbit_circles_the_ferret_at_its_speed() -> None:
	from chase.bounds import ArenaBounds

	box = ArenaBounds(0.0, 1000.0, 0.0, 1000.0)
	p = _orbit_policy()
	# On the circle with the ferret idle: sideways, at the slowest orbit speed.
	vx, vy = p._circle(_sc(760.0, 500.0, 500.0, 500.0), box)
	assert abs(vx) < 1.0 and math.hypot(vx, vy) == pytest.approx(200.0)
	# Ferret at 300 mm/s → ball at 300 + 150; at 600 mm/s → capped at 620.
	assert math.hypot(*p._circle(_sc(760.0, 500.0, 500.0, 500.0, 0.0, 300.0), box)) == pytest.approx(450.0)
	assert math.hypot(*p._circle(_sc(760.0, 500.0, 500.0, 500.0, 0.0, 600.0), box)) == pytest.approx(620.0)
	# Inside the circle it moves outward as well as round.
	vx, _ = p._circle(_sc(650.0, 500.0, 500.0, 500.0), box)
	assert vx > 50.0


def test_orbit_turns_back_before_a_wall() -> None:
	from chase.bounds import ArenaBounds

	box = ArenaBounds(0.0, 1000.0, 0.0, 1000.0)
	p = _orbit_policy()
	s = _sc(900.0, 950.0, 900.0, 690.0)  # ball between the ferret and the top wall
	p._orbit, p._orbit_until = 1, 99.0
	d0 = p._orbit_dir(s, box, 0.0, 1.0, 400.0)
	p._orbit, p._orbit_until = -1, 99.0
	d1 = p._orbit_dir(s, box, 0.0, 1.0, 400.0)
	# +1 rolls toward −x (open floor) and is kept; −1 rolls into the right wall and flips.
	assert d0 == d1 == 1


def test_default_contact_is_counted_without_a_hold() -> None:
	"""Rig owner, 9 Dec 2026: count the contact and carry on — no wait."""
	p = EngagePolicy(replace(sphero_prey_config(_base(), 600.0, 600.0), seed=1))
	p(_frame(1.0, (100.0, 100.0), (600.0, 600.0)), None, 0, 0, None)
	p.caught(1.0)
	assert p.unplanned_catches + p.wins == 1
	d = p(_frame(1.05, (100.0, 100.0), (600.0, 600.0)), None, 0, 0, None)
	assert d.reason != "caught"


def test_sphero_rules_are_loosened_and_gantry_kept() -> None:
	"""Rig owner, 9 Dec 2026: the ball is harmless; drop what costs play (walls stay)."""
	c = sphero_prey_config(_base(), 650.0, 600.0)
	assert c.clearance == 120.0 and c.approach_gain_per_s == 2.0 and c.slow_mm_s == 200.0
	assert c.cross_horizon_s == 0.3 and not c.give_way and c.turn_rate_deg_s == 720.0
	g = _base()
	assert g.give_way and g.slow_mm_s == 80.0 and g.clearance == g.capture_mm + 50.0



def test_provoke_cycle_approach_linger_dart() -> None:
	"""Idle ferret: the ball comes to its nose, lingers, then darts away fast."""
	from chase.bounds import ArenaBounds

	box = ArenaBounds(0.0, 1000.0, 0.0, 1000.0)
	p = _orbit_policy(escalate=False)  # provoke alone (no gentle stage first)
	s = _sc(800.0, 500.0, 500.0, 500.0, t=5.0)  # ferret idle, 300 mm off
	assert p._orbit_mode(s) == "provoke" and p._provoke["phase"] == "approach"
	vx, _ = p._provoke_cmd(s, box)
	assert vx < -100.0  # heading in toward the ferret
	near = _sc(640.0, 500.0, 500.0, 500.0, t=5.5)  # at the nose
	p._orbit_mode(near)
	assert p._provoke["phase"] == "linger"
	p._orbit_mode(_sc(640.0, 500.0, 500.0, 500.0, t=7.0))
	assert p._provoke["phase"] == "dart"
	vx, vy = p._provoke_cmd(_sc(640.0, 500.0, 500.0, 500.0, t=7.0), box)
	assert vx > 0.0 and 450.0 <= math.hypot(vx, vy) <= 620.0  # away, fast


def test_provoke_stops_when_the_ferret_chases() -> None:
	p = _orbit_policy(escalate=False)  # provoke alone (no gentle stage first)
	p._orbit_mode(_sc(800.0, 500.0, 500.0, 500.0, t=5.0))
	assert p._provoke is not None
	assert p._orbit_mode(_sc(800.0, 500.0, 500.0, 500.0, fvx=300.0, t=5.1)) != "provoke"
	assert p._provoke is None


def test_live_chase_test() -> None:
	from chase.engage import ferret_chasing

	assert ferret_chasing(0.0, 0.0, 300.0, 0.0, 300.0, 0.0)  # running at the ball
	assert not ferret_chasing(0.0, 0.0, 0.0, 300.0, 300.0, 0.0)  # running past it
	assert not ferret_chasing(0.0, 0.0, 120.0, 0.0, 300.0, 0.0)  # walking at it


def test_contact_ends_though_the_ball_flickers() -> None:
	from prey_eval.contact import ContactTracker

	c = ContactTracker(150.0)
	assert c.update(0.0, (100.0, 0.0), (0.0, 0.0), (0.0, 0.0), 0.0, False) == "contact_start"
	ends = []
	for k in range(1, 40):  # ferret 400 mm off; the ball unseen every other frame
		t = 0.1 * k
		ball = (400.0, 0.0) if k % 2 else None
		ends.append(c.update(t, ball, (0.0, 0.0), (0.0, 0.0), 0.0, False))
	assert "contact_end" in ends and c.episodes[0].end < 2.0


def test_still_ball_is_not_learned_away_after_a_miss() -> None:
	np = pytest.importorskip("numpy")
	pytest.importorskip("cv2")
	from prey_eval.ball_tracker import SceneTracker

	tr = SceneTracker(lambda x, y: (x, y), lambda x, y: (x, y), 1.0, 21.0)
	floor = np.full((300, 400), 120, np.uint8)
	tr.bg = tr._img(_img_frame(floor, 0.0))
	ball = _scene(ball=(200.0, 150.0))
	assert tr.update_scene(_img_frame(ball, 0.0))[0] is not None
	# 2 s at 200 fps with the ball there but not detected (as on the rig when the brightness
	# test misses it), then normal detection again.
	th, tr.thresh = tr.thresh, 1e6
	for k in range(1, 400):
		tr.update_scene(_img_frame(ball, k * 0.005))
	tr.thresh = th
	hit, _ = tr.update_scene(_img_frame(ball, 2.0))
	assert hit is not None and abs(hit[0] - 200.0) < 4.0


def test_escalation_gentle_then_provoke_then_burst() -> None:
	"""Rig owner, 10 Dec 2026: idle ferret → gentle lure 5–8 s → provoke; interest → burst."""
	from chase.bounds import ArenaBounds

	box = ArenaBounds(0.0, 1000.0, 0.0, 1000.0)
	p = _orbit_policy()
	p._last_chase_t = 0.0
	assert p._orbit_mode(_sc(800.0, 500.0, 500.0, 500.0, t=1.0)) == "orbit"  # within idle 1.5 s
	assert p._orbit_mode(_sc(800.0, 500.0, 500.0, 500.0, t=2.0)) == "gentle"
	p.mode = "gentle"
	vx, vy = p._circle(_sc(800.0, 500.0, 500.0, 500.0, t=2.0), box)
	assert math.hypot(vx, vy) == pytest.approx(120.0) and vx < 0.0  # slow, creeping in to 250 mm
	assert p._orbit_mode(_sc(800.0, 500.0, 500.0, 500.0, t=10.0)) == "provoke"  # 5–8 s on
	# Ferret walks toward the ball → no more luring; the next circling bursts to 450 mm/s.
	assert p._orbit_mode(_sc(800.0, 500.0, 500.0, 500.0, fvx=100.0, t=10.1)) == "orbit"
	p.mode = "orbit"
	assert math.hypot(*p._circle(_sc(760.0, 500.0, 500.0, 500.0, fvx=100.0, t=10.2), box)) == pytest.approx(450.0)
	assert math.hypot(*p._circle(_sc(760.0, 500.0, 500.0, 500.0, t=12.0), box)) == pytest.approx(200.0)



def test_lure_chase_toward_means_chase_else_a_ramping_lure() -> None:
	"""Rig owner, 10 Dec 2026: toward → aggressive chase; away/still → lure ramp."""
	from chase.bounds import ArenaBounds

	box = ArenaBounds(0.0, 1000.0, 0.0, 1000.0)
	p = _orbit_policy(style="lure_chase")
	p.mode = "lure"
	s0 = _sc(800.0, 500.0, 500.0, 500.0, fvx=-200.0, t=0.0)  # ferret walking away
	assert p._lure_chase_mode(s0) == "lure"
	p.mode = "lure"
	slow = math.hypot(*p._lure_chase_cmd(_sc(800.0, 500.0, 500.0, 500.0, t=0.1), box))
	p._lure_t0 = 0.0
	fast = math.hypot(*p._lure_chase_cmd(_sc(800.0, 500.0, 500.0, 500.0, t=6.0), box))
	assert slow < 150.0 and fast == pytest.approx(450.0)  # ramps 120 → 450 over 6 s
	# Ferret turns toward the ball → chase: full speed straight away from it at once.
	s1 = _sc(600.0, 500.0, 300.0, 500.0, fvx=150.0, t=7.0)  # open floor ahead of the ball
	assert p._lure_chase_mode(s1) == "chase"
	p.mode = "chase"
	vx, vy = p._lure_chase_cmd(s1, box)
	assert vx == pytest.approx(650.0) and abs(vy) < 1.0
	# After the break-away it circles fast; 1 s after the ferret stops coming → lure again.
	p.mode = "chase"
	assert math.hypot(*p._lure_chase_cmd(_sc(560.0, 500.0, 300.0, 500.0, t=7.8), box)) >= 450.0
	assert p._lure_chase_mode(_sc(560.0, 500.0, 300.0, 500.0, t=8.1)) == "lure"



def test_chase_does_not_outrun_the_ferret_beyond_the_cap() -> None:
	"""Rig owner, 10 Dec 2026: past ~380 mm the ball matches the ferret and curves back."""
	from chase.bounds import ArenaBounds

	box = ArenaBounds(0.0, 1000.0, 0.0, 1000.0)
	p = _orbit_policy(style="lure_chase")
	s = _sc(720.0, 500.0, 300.0, 500.0, fvx=250.0, t=7.0)  # 420 mm, ferret at 250 mm/s
	assert p._lure_chase_mode(s) == "chase"
	p.mode = "chase"
	vx, vy = p._lure_chase_cmd(s, box)
	assert math.hypot(vx, vy) == pytest.approx(250.0)  # no break-away, ferret's speed
	assert vx < 0.0  # curving back in toward the orbit radius
	near = _sc(560.0, 500.0, 300.0, 500.0, fvx=250.0, t=7.5)  # 260 mm: fast again
	assert math.hypot(*p._lure_chase_cmd(near, box)) >= 450.0


def _ferret_img(cx: float, cy: float, facing_right: bool):
	"""Floor with a dark ferret: a 300×80 mm body and a thin 150×16 mm tail (1 mm per px)."""
	np = pytest.importorskip("numpy")
	cv2 = pytest.importorskip("cv2")
	img = np.full((400, 700), 160, np.uint8)
	cv2.ellipse(img, (int(cx), int(cy)), (150, 40), 0, 0, 360, 40, -1)
	tx = cx - 210 if facing_right else cx + 210
	cv2.ellipse(img, (int(tx), int(cy)), (75, 8), 0, 0, 360, 40, -1)
	return img


def test_tracker_finds_the_nose_at_the_thick_end() -> None:
	"""Rig owner, 10 Dec 2026: track the head so the ball can be kept in the ferret's sight."""
	np = pytest.importorskip("numpy")
	from prey_eval.ball_tracker import SceneTracker

	tr = SceneTracker(lambda x, y: (x, y), lambda x, y: (x, y), 1.0, 42.0)
	tr.bg = tr._img(_img_frame(np.full((400, 700), 160, np.uint8), 0.0))
	tr.find_ferret = True
	for k, facing in enumerate((True, True, False)):
		tr._head_prev = None  # a fresh look each time: thickness alone decides
		tr.update_scene(_img_frame(_ferret_img(350, 200, facing), 0.1 * (k + 1)))
		assert tr.nose_mm is not None
		assert (tr.nose_mm[0] > 450) if facing else (tr.nose_mm[0] < 250)
		assert (tr.tail_mm[0] < 200) if facing else (tr.tail_mm[0] > 500)


def test_front_lure_works_in_front_of_the_nose() -> None:
	"""Ball ahead of the nose → steers to a point ahead; ball behind → goes round, never in."""
	from chase.bounds import ArenaBounds

	box = ArenaBounds(0.0, 1200.0, 0.0, 1000.0)
	p = _orbit_policy(style="lure_chase")
	p.mode, p._lure_t0 = "lure", 0.0
	p.head = ((650.0, 500.0), (500.0, 500.0))  # facing +x, nose 150 mm ahead of the centre
	ahead = _sc(950.0, 500.0, 500.0, 500.0, t=0.0)  # ball 300 mm ahead of the nose
	vx, vy = p._lure_chase_cmd(ahead, box)
	assert vx < 0.0  # in toward the lure distance in front of the nose (250 mm at the start)
	behind = _sc(200.0, 520.0, 500.0, 500.0, t=0.0)  # ball 300 mm behind the body
	vx, vy = p._lure_chase_cmd(behind, box)
	ux, uy = (200.0 - 500.0) / 300.7, 20.0 / 300.7
	assert vx * ux + vy * uy >= -1.0  # not in toward the ferret's back
	assert abs(vy) > abs(vx) and vy > 0.0  # round the near side (it is below the line: +y) to the front
	above = _sc(200.0, 480.0, 500.0, 500.0, t=0.0)  # mirror image: round the top
	assert p._lure_chase_cmd(above, box)[1] < 0.0


def test_loop_timing_splits_pc_skips_from_camera_drops() -> None:
	from prey_eval.prey_results import loop_timing
	rows = [{"t_s": 0.1 * b, "new_frame": 1, "cam_block": b, "cam_skipped": k, "cam_ts_s": 0.005 * b, "grab_s": 0.005 * b + 0.008 + d}
		for b, k, d in ((1, 0, 0.0), (2, 0, 0.001), (5, 1, 0.0), (6, 0, 0.002))]
	sends = [(0.1, 0.15, 0.27, 0, 100), (0.2, 0.27, 0.39, 0, 120), (0.4, 0.4, 0.52, 0, 0)]
	lt = loop_timing(rows, sends)
	assert lt["frames_missing"] == 2 and lt["frames_skipped_by_pc"] == 1 and lt["frames_lost_before_pc"] == 1
	assert lt["frame_late_ms"]["max"] == pytest.approx(2.0)
	assert lt["ble_sends"] == 3 and lt["ble_send_ms"]["p50"] == pytest.approx(120.0)
	assert lt["ble_wait_ms"]["max"] == pytest.approx(70.0)


def test_pylon_frame_reads_block_id_and_skipped_count() -> None:
	from basler.pylon_camera import _grab_int

	class Grab:
		BlockID = 42

		def GetNumberOfSkippedImages(self):
			return 3

	assert _grab_int(Grab(), ("BlockID",)) == 42
	assert _grab_int(Grab(), ("GetNumberOfSkippedImages",)) == 3
	assert _grab_int(object(), ("BlockID",)) == -1
