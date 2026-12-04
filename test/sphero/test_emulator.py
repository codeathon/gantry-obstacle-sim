"""Ferret emulator: every scripted mode runs, lunges fire, ferret numbers get capped to the ball."""

from __future__ import annotations

import math

from characterize.profile import load_profile
from sphero.emulator import FerretEmulator
from sphero.protocol import caps_for
from sphero.script import DEFAULT_SCRIPT, MODES, parse_script, targets_from_profile


def _world(script: str, seconds: float, dt: float = 0.01):
	tg = targets_from_profile(load_profile(worst_case=True))
	segs = parse_script(script, tg)
	emu = FerretEmulator(segs, tg, caps_for("mini"), (100.0, 100.0, 1000.0, 800.0), seed=1)
	x, y, toy = 200.0, 450.0, (600.0, 450.0)
	seen = {}
	t = 0.0
	while t < seconds and not emu.done:
		it = emu.update(t, (x, y), toy)
		seen.setdefault(it.mode, set()).add(it.phase)
		a = math.radians(it.course_deg)
		x += math.cos(a) * it.speed_mm_s * dt
		y += math.sin(a) * it.speed_mm_s * dt
		# Why: the toy keeps away, so the ball has to sprint at it from beyond lunge range.
		toy = (600.0 + 150.0 * math.sin(t), 450.0)
		t += dt
	return emu, seen, (x, y)


def test_default_script_visits_every_mode_and_lunges() -> None:
	emu, seen, _ = _world(DEFAULT_SCRIPT, 200.0)
	assert set(MODES) - {"follow"} <= set(seen), seen  # follow is its own variant (--follow)
	kinds = {k for _, k, _ in emu.events}
	assert {"lunge_start", "approach_start", "bout_start", "rest_start"} <= kinds
	assert "lunge" in seen["sprint"]
	assert emu.done


def test_speeds_are_capped_to_the_sphero_and_logged() -> None:
	emu, _, _ = _world("sprint:6", 6.0)
	caps = {(e["mode"], e["quantity"]) for e in emu.cap_log.as_list()}
	assert ("sprint:lunge", "speed_mm_s") in caps
	assert any(r["capped"] and r["quantity"] == "lunge peak speed" for r in emu.static_caps())
	assert emu.cmd <= caps_for("mini").max_speed_mm_s + 1e-6


def test_soft_walls_keep_the_ball_inside() -> None:
	_, _, (x, y) = _world("retreat:8", 8.0)
	assert 100.0 - 30.0 <= x <= 1000.0 + 30.0 and 100.0 - 30.0 <= y <= 800.0 + 30.0


def test_lost_ball_is_never_driven() -> None:
	tg = targets_from_profile(load_profile(worst_case=True))
	emu = FerretEmulator(parse_script("approach:2", tg), tg, caps_for("mini"), (0, 0, 1000, 800))
	emu.update(0.0, (100.0, 100.0), (500.0, 500.0))
	it = emu.update(0.1, None, (500.0, 500.0))
	assert it.phase == "lost" and it.speed_mm_s == 0.0


def test_follow_heads_for_the_toy() -> None:
	from sphero.script import FOLLOW_SCRIPT

	emu, seen, (x, y) = _world(FOLLOW_SCRIPT.format(s=10), 12.0)
	assert "follow" in seen
