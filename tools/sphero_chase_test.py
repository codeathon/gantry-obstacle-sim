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
	python3 tools/sphero_chase_test.py --sphero-name SM-6399 --prey 120    # the FERRET chases the ball

Prey mode (--prey SECONDS): the real ferret chases the Sphero; the gantry stays off (take its
toy out of the arena). The ball is driven by the engagement policy with the Sphero settings
of chase.sphero_prey; writes results/sphero_prey/<run_id>/ (recording.csv, events.csv,
summary.json). --age-pnd picks the ferret's numbers the policy plans against.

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
	_prey_args(p)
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
	# Why 200: the overhead acA1300-200um (the rig's only 200 Hz camera) does ~203 fps at full
	# 1280×1024 with a 2 ms exposure; 169 was only what earlier latency runs were measured at.
	p.add_argument("--fps", type=float, default=200.0, help="camera frame rate (default 200)")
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


def _prey_args(p: argparse.ArgumentParser) -> None:
	p.add_argument("--prey", type=float, default=None, metavar="SECONDS",
		help="prey mode: the real ferret chases the Sphero for SECONDS (gantry off, its toy out)")
	p.add_argument("--prey-lag-s", type=float, default=None,
		help="prey mode: camera frame → ball moving, s (default chase.sphero_prey.SPHERO_LAG_S)")
	p.add_argument("--prey-set", action="append", default=[], metavar="FIELD=VALUE",
		help="prey mode: policy override, e.g. tease_band_mm=250 or win_every=2,4 (repeatable)")
	p.add_argument("--prey-style", choices=("lure_chase", "orbit", "classic"), default="lure_chase",
		help="prey mode: 'lure_chase' (default, 10 Dec 2026): ferret coming toward the ball → fast break-away and "
			"fast circling; otherwise a lure ramping from gentle to bold over 6 s. 'orbit' circles the ferret at ~260 mm at its speed + 150 mm/s (200–560), "
			"copied from the phone-driven video of 9 Dec 2026; 'classic' is the 8 Dec play modes")
	w = p.add_mutually_exclusive_group()
	w.add_argument("--wins", dest="wins", action="store_true", default=None,
		help="prey mode: planned wins on — every 3–5 approaches the ball slows and lets the ferret catch it "
			"(default on for orbit/classic, off for lure_chase)")
	w.add_argument("--no-wins", dest="wins", action="store_false", help="prey mode: planned wins off")
	p.add_argument("--prey-still", action="store_true",
		help="prey mode control: the ball is never driven (no calibration); ferret, contacts and pushes are still scored")
	p.add_argument("--ball-test", action="store_true",
		help="no ferret: the ball drives a planned route at 3 speeds; route + tracked path on video.mp4 and "
			"ball_test_map.png; scores detection, jitter, speed, delays, distance from the route (implies --save-video)")
	p.add_argument("--ball-color", choices=("white", "blue"), default="white",
		help="prey mode: ball light during the trial (default white: about twice the camera contrast of blue, "
			"and ferrets have ~14 L cones per S cone)")
	p.add_argument("--held-stop", action="store_true",
		help="prey mode: motors off while the ball is hidden against the ferret (default: short pushes away from it)")
	p.add_argument("--contact-pause", action="store_true",
		help="prey mode: motors off while the ferret touches the ball, until it steps back 1.5 s. Default off: "
			"any contact is counted and the ball carries on (no hold; --prey-set caught_hold_s=3 for a 3 s hold)")
	p.add_argument("--no-contact-pause", action="store_true", help=argparse.SUPPRESS)  # Why: the default now; kept so old commands run
	p.add_argument("--save-video", action="store_true",
		help="prey mode: write video.mp4 into the run folder (tracking drawn on, t_s stamped; needs ffmpeg)")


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
	if a.prey or a.ball_test:
		return run_prey(a, profile)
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


def run_prey(a: argparse.Namespace, fp) -> dict:
	"""Prey mode (module docstring): ferret chases the Sphero."""
	from chase.engage import EngageConfig
	from chase.sphero_prey import SPHERO_LAG_S
	from prey_eval.prey_results import prey_run_info, save_prey_run
	from prey_eval.prey_rig import build_prey_dry_rig, build_prey_live_rig
	from prey_eval.prey_session import PreyOptions, PreySession
	from simulation.adversary import FerretModel

	base = EngageConfig(capture_mm=fp.capture_radius_mm, lunge_mm=fp.lunge_distance_mm,
		ferret_accel_mm_s2=fp.max_accel_mm_s2, ferret_peak_mm_s=fp.peak_speed_mm_s, ferret_cruise_mm_s=fp.max_speed_mm_s,
		loop_delay_s=SPHERO_LAG_S, toy_error_mm=0.0, gantry_accel_mm_s2=1.0, gantry_speed_mm_s=1.0)
	results = Path(a.results) if a.results else ROOT / ("results/dry-run" if a.dry_run else "results")
	if a.dry_run:
		fm = FerretModel(fp.max_speed_mm_s, fp.peak_speed_mm_s, fp.max_accel_mm_s2, fp.lunge_distance_mm,
			fp.capture_radius_mm, bout_s=fp.engagement_bout_s, rest_s=fp.engagement_rest_s)
		rig = build_prey_dry_rig(_rig_options(a), fm)
	else:
		rig = build_prey_live_rig(_rig_options(a))
	opts = SessionOptions([], None, full_calibration=a.calibrate, battery_min_pct=a.battery_min, seed=a.seed,
		cal_path=results / "sphero_calibration.json" if a.dry_run else None,
		prompt=None if a.dry_run or a.no_prompt else input, no_lift=a.no_lift)
	import time

	a.run_id = time.strftime("%Y%m%d-%H%M%S") + ("-dry" if a.dry_run else "")
	run_dir = results / "sphero_prey" / a.run_id
	run_dir.mkdir(parents=True, exist_ok=True)
	prey = PreyOptions(a.prey or 0.0, base, a.prey_lag_s or SPHERO_LAG_S, {"style": a.prey_style, **_wins_override(a.wins), **_prey_overrides(a.prey_set)}, drive=not a.prey_still,
		video_path=run_dir / "video.mp4" if a.save_video or a.ball_test else None, ball_test=a.ball_test, out_dir=run_dir,
		contact_pause=a.contact_pause, held_nudge=not a.held_stop,
		ball_rgb=(0, 0, 255) if a.ball_color == "blue" else (255, 255, 255))
	res = PreySession(rig, opts, prey).run()
	run_dir, m = save_prey_run(results, prey_run_info(a, res, rig, fp.label), res, rig)
	_print_prey(res, m, run_dir)
	return m


def _wins_override(wins: bool | None) -> dict:
	"""--wins / --no-wins → win_every (None: the style's own default)."""
	from chase.sphero_prey import NO_WINS, PREY_DEFAULTS

	if wins is None:
		return {}
	return {"win_every": PREY_DEFAULTS["win_every"] if wins else NO_WINS}


def _prey_overrides(items: list[str]) -> dict:
	out = {}
	for it in items:
		k, v = it.split("=", 1)
		if k == "win_every":
			out[k] = tuple(int(x) for x in v.split(","))
		elif "," in v:  # a range, e.g. orbit_hold_s=1,2 or provoke_dart_mm_s=600,2000
			out[k] = tuple(float(x) for x in v.split(","))
		else:
			out[k] = float(v)
	return out


def _print_loop(lt: dict) -> None:
	"""Camera drops and BLE sends (logged from 11 Dec 2026)."""
	if lt.get("frames_lost_before_pc") is not None:
		print(f"camera frames: {lt['frames_lost_before_pc']} lost before the PC, "
			f"{lt['frames_skipped_by_pc']} skipped while the PC was busy")
	elif lt.get("frames_missing") is not None:
		print(f"camera frames: {lt['frames_missing']} missing between processed frames")
	if lt.get("ble_sends"):
		w, d = lt["ble_wait_ms"], lt["ble_send_ms"]
		print(f"bluetooth: {lt['ble_sends']} sends ({lt['ble_sends_per_s']}/s), wait for slot median {w['p50']:.0f} ms, "
			f"send median {d['p50']:.0f} ms")


def _print_prey(res, m: dict, run_dir: Path) -> None:
	print(f"\nrun → {run_dir}")
	if res.abort:
		print(f"ABORTED: {res.abort}")
	print(f"camera: {m.get('frames_per_s')} frames/s handled by the loop (camera reports "
		f"{(m.get('run') or {}).get('camera_fps_reported', 'n/a')} fps)")
	_print_loop(m.get("loop_timing") or {})
	if m.get("ball_test"):
		_print_ball_test(m["ball_test"])
	v = (m.get("run") or {}).get("video")
	if v and m.get("ball_test"):
		print(f"video: {v.get('path')} ({v.get('frames')} frames, {v.get('dropped')} dropped){'; ' + v['error'] if v.get('error') else ''}")
	if not m.get("zones") or m.get("ball_test"):
		return
	c, z = m["contacts"], m["zones"]
	print(f"{m['run_s']} s, both tracked {m['both_tracked_s']} s (ferret seen {m['ferret_seen_share']:.0%}, "
		f"ball seen {m['ball_seen_share']:.0%}), ball held {m['held_s']} s")
	print("time at distance: " + ", ".join(f"{k} {v:.0%}" for k, v in z.items() if v is not None))
	if c:
		print(f"contacts: {c['n']} ({c['per_min']}/min, {c['contact_s']} s in all, longest {c['longest_episode_s']} s) — "
			f"catches {c['catches']}, touches {c['touches']}, bumps {c['bumps']}")
		print(f"pushes: {c['push_bouts']} bouts, {c['push_s']} s, ball pushed {c['push_mm']} mm")
	print(f"ferret chases: {m['chases']['n']} (reached the ball {m['chases']['reached_ball']}); "
		f"live CHASING on {m['live_chase']['s']} s in {m['live_chase']['bouts']} bouts")
	if m["modes"]:
		print("ball behaviour: " + ", ".join(f"{k} {v:.0%}" for k, v in m["modes"].items()))
	v = (m.get("run") or {}).get("video")
	if v:
		print(f"video: {v.get('path')} ({v.get('frames')} frames, {v.get('dropped')} dropped){'; ' + v['error'] if v.get('error') else ''}")


def _print_ball_test(b: dict) -> None:
	j = b.get("still_jitter_mm") or {}
	print(f"\nBALL TEST: ball detected in {b.get('detection_share', 0):.1%} of frames (longest gap {b.get('longest_gap_s')} s); "
		f"still-ball jitter sd x {j.get('sd_x')} / y {j.get('sd_y')} mm, 95% within {j.get('p95_radius')} mm")
	for lap in b.get("laps", []):
		print(f"  lap {lap['lap']} at {lap['v_cmd']:.0f} mm/s: {lap['arrived']}/{lap['legs']} corners reached; off the route "
			f"median {lap['cross_track_median_mm']} / 95% {lap['cross_track_p95_mm']} / max {lap['cross_track_max_mm']} mm; "
			f"stop error at corners median {lap['corner_error_median_mm']}, max {lap['corner_error_max_mm']} mm")
	print("  leg                   cmd mm/s  measured  heading err°  start delay s  stop time s  result")
	for l in b.get("legs", []):
		print(f"  {l['name']:<20} {l['v_cmd']:>8.0f}  {l['v_measured'] if l['v_measured'] is not None else '-':>8}  "
			f"{l['heading_error_deg'] if l['heading_error_deg'] is not None else '-':>12}  "
			f"{l['start_delay_s'] if l['start_delay_s'] is not None else '-':>13}  "
			f"{l['stop_time_s'] if l['stop_time_s'] is not None else '-':>11}  {l['result']}")
	if b.get("map"):
		print(f"  map: {b['map']}")
	if b.get("heading_trim_deg") is not None:
		print(f"  heading trim learned from the camera: {b['heading_trim_deg']:+.1f}° (calibrated aim was off by this)")
	if b.get("speed_scale") is not None:
		print(f"  speed scale learned from the camera: ×{b['speed_scale']:.3f} (measured / commanded, after the speed runs)")
	for r in b.get("speed_runs") or []:
		print(f"  speed run {r['units']:>3} units: {r['mm_s']} mm/s{'' if r['steady'] else ' (still speeding up: a lower bound)'}")
	if b.get("speed_table"):
		print("  speed table now: " + ", ".join(f"{u}→{v:.0f}" for u, v in b["speed_table"]))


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
