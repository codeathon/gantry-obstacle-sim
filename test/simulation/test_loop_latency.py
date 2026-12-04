"""Measured loop timing reaches the sim, and the import/marker tools behave."""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import numpy as np
import pytest

from simulation.config import load_sim_config
from simulation.latency import FERRET_EXCLUDE_FLOOR_MM, load_loop_latency
from simulation.zaber_sim import SimulatedGantry

ROOT = Path(__file__).resolve().parents[2]


def _tool(name: str):
	spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
	mod = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(mod)
	return mod


def _latency_json(tmp_path: Path, **toy) -> Path:
	p = tmp_path / "loop_latency.json"
	p.write_text(json.dumps({
		"camera": {"exposure_ms": 2.0, "frame_interval_ms": 5.91},
		"median_ms": {"capture": 7.8, "detect": 1.0, "decide": 1.2, "command_rtt": 11.0, "motion_onset": 21.2},
		"toy": {"lag_ms": 10.0, "error_p90_mm": 9.0, **toy},
	}))
	return p


def test_repo_latency_file_is_loaded_into_sim_config():
	lat = load_loop_latency()
	assert lat is not None
	cfg = load_sim_config()
	assert cfg.zaber.command_rtt_ms == pytest.approx(lat.command_rtt_ms)
	assert cfg.zaber.motion_onset_ms == pytest.approx(lat.motion_onset_ms)
	assert cfg.camera.usb_transfer_ms == pytest.approx(lat.capture_ms - lat.exposure_ms)


def test_stage_sums_and_toy_lag(tmp_path):
	lat = load_loop_latency(_latency_json(tmp_path))
	assert lat.frame_to_motion_ms == pytest.approx(7.8 + 1.0 + 1.2 + 21.2)
	assert lat.frame_to_toy_ms == pytest.approx(lat.frame_to_motion_ms + 10.0)
	assert lat.usb_transfer_ms == pytest.approx(5.8)


def test_ferret_exclusion_only_widens_for_a_bigger_toy(tmp_path):
	small = load_loop_latency(_latency_json(tmp_path, diameter_mm=60.0))
	assert small.ferret_exclude_mm() == FERRET_EXCLUDE_FLOOR_MM
	big = load_loop_latency(_latency_json(tmp_path, diameter_mm=300.0))
	assert big.ferret_exclude_mm() == pytest.approx(150.0 + 9.0 + 30.0)


def test_sim_gantry_moves_at_motion_onset_not_at_ack():
	g = SimulatedGantry(0, 0, 1000, 5000, rtt_ms=11.0, width_mm=2000, height_mm=2000, motion_onset_ms=21.0)
	g.move_velocity(0.0, 200.0)
	t = 0.0
	while t < 0.020:
		t += 0.001
		g.step(0.001, t)
	assert g.y_mm == 0.0
	while t < 0.040:
		t += 0.001
		g.step(0.001, t)
	assert g.y_mm > 0.0


def test_import_recovers_known_toy_lag():
	imp = _tool("import_loop_latency")
	t = np.arange(0.0, 300.0, 5.91)
	toy = imp.carriage_mm(t - 12.0, 21.2, 4291.5, 200.0)
	follow = imp.toy_follow({0: (t, toy), 1: (t, toy + 0.3)}, 21.2, 4291.5, 200.0)
	assert follow["lag_ms"] == pytest.approx(12.0, abs=6.0)  # one frame of quantisation
	assert follow["error_p90_mm"] < 4.0


def _floor_and_toy(toy_grey: int):
	bg = np.tile(np.repeat(np.array([80, 150], np.uint8), 26), 20)[None, :].repeat(400, axis=0)
	img = bg.copy()
	img[180:230, 300:350] = toy_grey
	return bg, img


@pytest.mark.parametrize("grey,polarity", [(220, "bright"), (20, "dark")])
def test_marker_calibration_follows_the_tape(grey, polarity):
	llt = _tool("loop_latency_test")
	bg, img = _floor_and_toy(grey)
	args = types.SimpleNamespace(thr=30, min_area_px=300, scale=0.5, marker_level=None)
	det, stats = llt.calibrate_marker(bg, img, args)
	assert stats["polarity"] == polarity
	x, y = det.find(img)
	assert (x, y) == pytest.approx((324.5, 204.5), abs=1.5)
	assert det.find(bg) is None


def test_marker_calibration_refuses_a_floor_coloured_tape():
	llt = _tool("loop_latency_test")
	bg, img = _floor_and_toy(115)
	args = types.SimpleNamespace(thr=30, min_area_px=300, scale=0.5, marker_level=None)
	with pytest.raises(SystemExit, match="too close to the floor"):
		llt.calibrate_marker(bg, img, args)


def test_import_keeps_y_when_x_is_added_and_plans_for_the_slower_axis():
	imp = _tool("import_loop_latency")
	run = lambda ax, onset, lag: {"run": f"{ax}.json", "axis": ax, "exposure_ms": 2.0, "frame_interval_ms": 5.91,
		"marker": None, "toy": {"lag_ms": lag, "error_p90_mm": 8.0},
		"median": {"capture": 7.8, "detect": 1.0, "decide": 1.2, "command_rtt": 11.0, "motion_onset": onset}}
	y_only = imp.pool([run("Y", 21.2, 10.0)])
	both = imp.pool([run("X", 25.0, 14.0)], y_only)
	assert set(both["per_axis"]) == {"X", "Y"}
	assert both["per_axis"]["Y"]["motion_onset_ms"] == 21.2
	assert both["median_ms"]["motion_onset"] == 25.0
	assert both["toy"]["lag_ms"] == 14.0
