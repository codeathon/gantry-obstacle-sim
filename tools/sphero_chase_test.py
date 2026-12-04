#!/usr/bin/env python3
"""Sphero-as-ferret chase test: score how the prey toy responds to a scripted ferret.

A Sphero plays the ferret on the arena floor; the live chase stack (overhead Ace →
AnimalDetector → EngagePolicy → ChaseController → Zaber gantry) chases with the toy. The
Sphero runs a script of ferret behaviours (still, stalk, approach, sprint/lunge, orbit,
zigzag, retreat, rest, kit bouts) at the measured ferret's speeds and accelerations
(config/ferret_profile.json), capped to what the ball can do.

Each run: connect → camera warm-up → heading (and, first time or --calibrate, speed)
calibration → tracking check → chase. Writes results/sphero_chase/<run_id>/ (recording.csv,
events.csv, metrics.json, meta.json) and appends one row to results/prey_performance.csv.

	python3 tools/sphero_chase_test.py --dry-run                          # anywhere, no hardware
	python3 tools/sphero_chase_test.py --list                             # scan for Spheros
	python3 tools/sphero_chase_test.py --sphero-name SM-6399 --calibrate  # first run on the rig
	python3 tools/sphero_chase_test.py --sphero-name SM-6399 --script sprint:20,bouts:30
	python3 tools/sphero_chase_test.py --sphero-name SM-6399 --follow 60   # ball just follows the toy

Ctrl-C stops the Sphero and the gantry and still saves what was recorded.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Why: run as a plain script from the repo, like the other rig tools.
sys.path.insert(0, str(ROOT / "src"))

from characterize.profile import load_profile  # noqa: E402
from prey_eval.results import run_info, save_run  # noqa: E402
from prey_eval.rig import RigOptions, build_dry_rig, build_live_rig  # noqa: E402
from prey_eval.session import Session, SessionOptions  # noqa: E402
from sphero.script import DEFAULT_SCRIPT, FOLLOW_SCRIPT, MODES, parse_script, targets_from_profile  # noqa: E402


def parse(argv: list[str]) -> argparse.Namespace:
	p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	p.add_argument("--dry-run", action="store_true", help="simulated Sphero, gantry and camera")
	p.add_argument("--list", action="store_true", help="scan for Spheros over BLE and exit")
	p.add_argument("--sphero-name", default=None, help="BLE name, e.g. SM-6399 (case and hyphen ignored); default first Sphero found")
	p.add_argument("--model", default="mini", help="dry run only: mini | bolt | sprk")
	p.add_argument("--age-pnd", type=float, default=None,
		help="ferret age band from config/ferret_profile.json; default the P30–51 worst case")
	p.add_argument("--script", default=DEFAULT_SCRIPT, help="mode:seconds,... modes: " + ", ".join(MODES))
	p.add_argument("--follow", type=float, default=None, metavar="SECONDS",
		help="variant: the ball just follows the toy for SECONDS (after 3 s still), no ferret tactics")
	p.add_argument("--follow-gap-mm", type=float, default=300.0, help="follow: distance to trail the toy at")
	p.add_argument("--follow-speed", type=float, default=None,
		help="follow speed mm/s (default the profile's cruise speed; capped at the ball's top speed)")
	p.add_argument("--policy-vs", choices=("ferret", "sphero"), default="ferret",
		help="size the toy's safe gap for the age band's ferret (default) or for the measured Sphero")
	p.add_argument("--tease-band-mm", type=float, default=None, help="policy play band beyond the safe gap")
	p.add_argument("--lure-beyond-mm", type=float, default=None, help="policy: come closer when this far past the band")
	p.add_argument("--max-engagement", action="store_true",
		help="preset: --policy-vs sphero --tease-band-mm 250 --lure-beyond-mm 100 (best play share in the dry-run sweep of 3 Dec 2026)")
	p.add_argument("--repeat", type=int, default=1, help="run the script this many times")
	p.add_argument("--seed", type=int, default=0)
	p.add_argument("--calibrate", action="store_true", help="full speed calibration (stored per Sphero)")
	p.add_argument("--strict-check", action="store_true",
		help="stop if the ferret detector does not track the ball cleanly (default: warn, mark check_ok=0)")
	p.add_argument("--lone-blob-is-ferret", action="store_true",
		help="ferret detector without its 'lone blob = toy' rule (an experiment; recorded in the run)")
	p.add_argument("--stack-exclude-mm", type=float, default=None,
		help="test-only ferret-detector ignore disc round the toy (production 150 mm; ~70 fits the toy)")
	p.add_argument("--results", default=None, help="default results/ (results/dry-run/ with --dry-run)")
	p.add_argument("--serial", default="24676894", help="overhead camera serial")
	p.add_argument("--exposure-us", type=float, default=2000.0)
	p.add_argument("--fps", type=float, default=169.0)
	p.add_argument("--arena-mm", default=None, help="x0,y0,x1,y1 floor box in camera arena mm (default: camera view)")
	p.add_argument("--wall-margin-mm", type=float, default=80.0)
	p.add_argument("--standoff-mm", type=float, default=120.0, help="closest the Sphero drives to the toy")
	p.add_argument("--battery-min", type=float, default=15.0, help="stop below this charge (%%)")
	p.add_argument("--sphero-level", type=int, default=30, help="dry run: ball grey level (Mini body ~30, white ~193)")
	p.add_argument("--render-width", type=int, default=640, help="dry run: rendered camera width (px)")
	p.add_argument("--no-prompt", action="store_true",
		help="live: do not ask to lift/place the ball (it must then be off the floor at start)")
	p.add_argument("--no-lift", action="store_true",
		help="nobody at the rig: learn the empty arena by driving the ball to a few spots instead of lifting it")
	p.add_argument("--profile", action="store_true",
		help="profile the run (cProfile); writes profile.txt with the slowest calls into the run folder")
	p.add_argument("--note", default="")
	return p.parse_args(argv)


def _rig_options(a: argparse.Namespace) -> RigOptions:
	box = tuple(float(v) for v in a.arena_mm.split(",")) if a.arena_mm else None
	return RigOptions(dry_run=a.dry_run, sphero_name=a.sphero_name, sphero_model=a.model, serial=a.serial,
		exposure_us=a.exposure_us, fps=a.fps, render_width_px=a.render_width, seed=a.seed, arena_mm=box,
		wall_margin_mm=a.wall_margin_mm, sphero_level=a.sphero_level, lone_blob_is_toy=not a.lone_blob_is_ferret,
		stack_exclude_mm=a.stack_exclude_mm)


def main(argv: list[str] | None = None) -> dict:
	a = parse(sys.argv[1:] if argv is None else argv)
	if a.list:
		from sphero.real import list_spheros

		print("\n".join(list_spheros()) or "no Sphero found (charged, awake, BLE on?)")
		return {}
	profile = load_profile(age_pnd=a.age_pnd, worst_case=a.age_pnd is None)
	targets = targets_from_profile(profile)
	if a.max_engagement:
		a.policy_vs = "sphero"
		a.tease_band_mm = a.tease_band_mm or 250.0
		a.lure_beyond_mm = a.lure_beyond_mm if a.lure_beyond_mm is not None else 100.0
	targets = dataclasses.replace(targets, follow_mm_s=a.follow_speed or 0.0, follow_gap_mm=a.follow_gap_mm)
	script = FOLLOW_SCRIPT.format(s=a.follow) if a.follow else a.script
	a.script = script  # Why: the run record and performance row name what actually ran
	results = Path(a.results) if a.results else ROOT / ("results/dry-run" if a.dry_run else "results")
	rig = build_dry_rig(_rig_options(a)) if a.dry_run else build_live_rig(_rig_options(a))
	opts = SessionOptions(parse_script(script, targets, a.repeat), targets, full_calibration=a.calibrate,
		strict_check=a.strict_check, battery_min_pct=a.battery_min, standoff_mm=a.standoff_mm, seed=a.seed,
		# Why: a dry run must not overwrite the real Sphero's stored calibration.
		cal_path=results / "sphero_calibration.json" if a.dry_run else None,
		prompt=None if a.dry_run or a.no_prompt else input, policy_pursuer=a.policy_vs, no_lift=a.no_lift,
		policy_overrides={k: v for k, v in (("tease_band_mm", a.tease_band_mm), ("lure_beyond_mm", a.lure_beyond_mm)) if v is not None})
	prof = None
	if a.profile:
		import cProfile

		prof = cProfile.Profile()
		prof.enable()
	res = Session(rig, opts).run()
	if prof is not None:
		prof.disable()
	info = run_info(a, res, rig, profile.label)
	run_dir, metrics = save_run(results, info, res, rig)
	if prof is not None:
		_write_profile(prof, run_dir / "profile.txt")
	_print_summary(res, metrics, run_dir, results)
	return metrics


def _write_profile(prof, path: Path) -> None:
	import io
	import pstats

	buf = io.StringIO()
	st = pstats.Stats(prof, stream=buf)
	st.sort_stats("tottime").print_stats(30)
	st.sort_stats("cumulative").print_stats(40)
	path.write_text(buf.getvalue())
	print(f"profile → {path}")


def _print_summary(res, m: dict, run_dir: Path, results: Path) -> None:
	print(f"\nrun → {run_dir}")
	if res.abort:
		print(f"ABORTED: {res.abort}")
	if res.check is not None and not res.check.ok:
		print("tracking check: " + "; ".join(res.check.problems) + "\n" + res.check.advice)
	for row in res.static_caps:
		if row["capped"]:
			print(f"cap: {row['quantity']}: ferret {row['ferret']:.0f} → Sphero {row['sphero']:.0f} ({row['fraction']:.0%})")
	if m.get("states"):
		print(json.dumps({k: m[k] for k in ("states", "accuracy", "tracking")}, indent=1, default=str)[:4000])
		r = m["response"]["all"]
		print(f"response ({r['n']} onsets): seen→command {r['seen_to_command_s']} · command→toy "
			f"{r['command_to_toy_s']} · seen→toy {r['seen_to_toy_s']}")
	print(f"performance row → {results / 'prey_performance.csv'}")


if __name__ == "__main__":
	main()
