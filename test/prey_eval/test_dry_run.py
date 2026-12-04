"""Short end-to-end dry run: simulated Sphero + SimulatedGantry + rendered camera through the
real Experiment / AnimalDetector / EngagePolicy, then metrics and the performance CSV."""

from __future__ import annotations

import csv
import json

from characterize.profile import load_profile
from prey_eval.rig import RigOptions, build_dry_rig
from prey_eval.session import Session, SessionOptions
from sphero.script import parse_script, targets_from_profile


def test_dry_run_session_end_to_end(tmp_path) -> None:
	import argparse

	from prey_eval.results import run_info, save_run

	tg = targets_from_profile(load_profile(worst_case=True))
	rig = build_dry_rig(RigOptions(dry_run=True, render_width_px=400, fps=100.0, seed=2,
		lone_blob_is_toy=False, stack_exclude_mm=70.0))
	opts = SessionOptions(parse_script("still:0.5,approach:1.5,sprint:2", tg), tg, cal_levels=(60, 200),
		cal_path=tmp_path / "cal.json", seed=2, tick_s=0.002)
	res = Session(rig, opts).run()
	assert res.abort is None, res.abort
	assert res.calibration is not None and abs(
		(res.calibration.heading_zero_deg - rig.sim_sphero.aim_deg + 180) % 360 - 180) < 5.0
	assert (tmp_path / "cal.json").exists()
	args = argparse.Namespace(script="test", repeat=1, seed=2, note="")
	for _ in range(2):
		info = run_info(args, res, rig, "worst_case_kit")
		info["run_id"] += f"-{_}"
		run_dir, m = save_run(tmp_path, info, res, rig)
	assert (run_dir / "recording.csv").exists() and json.loads((run_dir / "metrics.json").read_text())["states"]
	assert {"still", "approach", "sprint"} <= {k.split(":")[0] for k in m["emulator"]["by_behaviour"]}
	with open(tmp_path / "prey_performance.csv") as f:
		assert len(list(csv.DictReader(f))) == 2
