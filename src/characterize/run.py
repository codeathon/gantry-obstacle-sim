"""Run a characterization protocol on the rig and record the session.

	PREY_ACE=1 PREY_ZABER=1 PYTHONPATH=src python -m characterize.run --protocol sprint_lure
	PYTHONPATH=src python -m characterize.run --sim --protocol reversals --duration 60 --autostart

Keys: s start/resume · e or space pause (toy stops) · c mark catch · m mark note · q quit
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from pathlib import Path

from characterize.keys import OperatorKeys
from characterize.profile import load_profile
from characterize.protocols import PROTOCOLS, ProtocolParams, build
from characterize.recorder import SessionRecorder, telemetry_row
from characterize.video import FrameWriter, TapGrabber, check_disk
from experiment.orchestrator import Experiment
from simulation.config import load_sim_config
from vision.ground_calib import ground_cam_for_serial
from vision.pipeline import TrackingPipeline
from vision.tracking_frame import TrialPhase

VIDEO_BIN = {"off": 0, "full": 1, "bin2": 2, "bin4": 4}


def main(argv: list[str] | None = None) -> Path:
	args = _parse(argv if argv is not None else sys.argv[1:])
	cfg = load_sim_config()
	gantry, grabber, fps, gsd = _open_rig(args, cfg)
	names = args.protocol.split(",")
	ferret = load_profile(age_pnd=args.age_pnd, worst_case=args.age_pnd is None)
	params = ProtocolParams(
		max_speed_mm_s=args.max_speed,
		contact_mm=args.contact_mm if args.contact_mm is not None else ferret.capture_radius_mm,
		trigger_mm=args.trigger_mm if args.trigger_mm is not None else ferret.lunge_distance_mm,
		extra=_extras(args.set),
	)
	protocol = build(names, params, args.seed, args.segment_s)
	rec = SessionRecorder(args.out, "+".join(names), _meta(args, cfg, params, fps, gsd, grabber))
	writer = FrameWriter(rec.dir, VIDEO_BIN[args.video]) if VIDEO_BIN[args.video] else None
	tap = TapGrabber(grabber, writer)
	exp = _experiment(gantry, tap, cfg, protocol, fps, gsd)
	keys = OperatorKeys()
	try:
		exp.start()
		_announce(rec, exp, writer, args, fps)
		keys.start()
		if args.autostart:
			_key(exp, rec, "s")
		_loop(exp, tap, rec, protocol, keys, writer, args)
	finally:
		keys.close()
		exp.shutdown()
		_close(rec, writer, tap, exp)
	return rec.dir


def _parse(argv: list[str]) -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Ferret characterization session")
	p.add_argument("--protocol", default="sprint_lure",
		help="one or comma list of: " + ", ".join(PROTOCOLS))
	p.add_argument("--segment-s", type=float, default=180.0, help="per protocol when a list is given")
	p.add_argument("--duration", type=float, default=0.0, help="stop after N s of wall time (0 = until q)")
	p.add_argument("--max-speed", type=float, default=1000.0, help="toy speed cap mm/s")
	p.add_argument("--age-pnd", type=float, default=None,
		help="animal age (postnatal day): picks that band of config/ferret_profile.json; default worst case")
	p.add_argument("--contact-mm", type=float, default=None, help="override: default = profile capture radius")
	p.add_argument("--trigger-mm", type=float, default=None, help="override sprint_lure trigger: default = profile lunge distance")
	p.add_argument("--video", choices=list(VIDEO_BIN), default=None)
	p.add_argument("--video-minutes", type=float, default=15.0, help="stop writing frames after this much running time")
	p.add_argument("--seed", type=int, default=int(time.time()) % 100000)
	p.add_argument("--out", default="captures/characterize")
	p.add_argument("--note", default="", help="free text stored in meta.json (animal, lighting, …)")
	p.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
		help="protocol knob, e.g. --set park_s=40 --set jink_s=0.3")
	p.add_argument("--autostart", action="store_true")
	p.add_argument("--sim", action="store_true", help="synthetic ferret + SimulatedGantry, no hardware")
	args = p.parse_args(argv)
	if args.video is None:
		args.video = "full" if args.sim else "bin2"
	return args


def _extras(items: list[str]) -> dict:
	out = {}
	for item in items:
		k, _, v = item.partition("=")
		out[k.strip()] = float(v)
	return out


def _open_rig(args, cfg):
	if args.sim:
		return _open_sim(cfg)
	# Why: a characterization run on a silent fallback would record fiction.
	for k in ("PREY_ACE", "PREY_ACE_REQUIRE", "PREY_ZABER", "PREY_ZABER_REQUIRE"):
		os.environ.setdefault(k, "1")
	from basler.factory import open_grabber
	from zaber.factory import open_gantry

	gantry = open_gantry(cfg)
	grabber = open_grabber()
	return gantry, grabber, cfg.camera.frame_rate_fps, cfg.camera.gsd_mm_per_px


def _open_sim(cfg):
	from basler.types import CameraFov
	from characterize.synthetic import SyntheticAceGrabber
	from zaber.factory import _open_simulated_gantry

	gantry = _open_simulated_gantry(cfg)
	w_px = 480
	gsd = cfg.camera.width_mm / w_px
	fov = CameraFov(w_px, int(round(cfg.camera.height_mm / gsd)), gsd_mm_per_px=gsd)

	def toy_state():
		# Why: sim travel == FOV, so rail mm are arena mm.
		return (*gantry.get_xy(), *gantry.get_velocity())

	fps = 100.0
	return gantry, SyntheticAceGrabber(toy_state, fov, fps=fps), fps, gsd


def _experiment(gantry, tap, cfg, protocol, fps: float, gsd: float) -> Experiment:
	ground = ground_cam_for_serial(str(getattr(tap, "serial", "") or ""))
	fov_fn = getattr(tap, "fov", None)
	fov = fov_fn() if callable(fov_fn) else None
	w = ground.width_mm if ground else (fov.width_mm if fov else cfg.camera.width_mm)
	h = ground.height_mm if ground else (fov.height_mm if fov else cfg.camera.height_mm)
	if fov is not None and ground is None:
		gsd = fov.gsd_mm_per_px
	return Experiment(
		gantry, tap, cfg=cfg.chase, width_mm=w, height_mm=h,
		period_ms=cfg.control_period_ms, stale_ms=cfg.stale_frame_ms,
		pipeline=TrackingPipeline(gsd, fps, ground=ground), policy=protocol,
	)


def _meta(args, cfg, params, fps: float, gsd: float, grabber) -> dict:
	meta = {
		"protocols": args.protocol.split(","), "seed": args.seed, "segment_s": args.segment_s,
		"params": dataclasses.asdict(params), "fps_nominal": fps, "gsd_mm_per_px": gsd,
		"video": args.video, "video_bin": VIDEO_BIN[args.video], "note": args.note,
		"sim": args.sim, "camera_serial": str(getattr(grabber, "serial", "") or ""),
		"age_pnd": args.age_pnd,
		"chase_policy": dataclasses.asdict(cfg.chase),
	}
	ferret = getattr(grabber, "ferret", None)
	if ferret is not None:
		# Why: ground truth lets analyze.py report recovery error on sim runs.
		meta["synthetic_ferret"] = dataclasses.asdict(ferret.m)
	return meta


def _announce(rec, exp, writer, args, fps: float) -> None:
	fov_w, fov_h = exp.fov_mm
	b = exp.chase._bounds
	rec.meta.update(fov_mm=[fov_w, fov_h], travel_mm=[b.x_min, b.x_max, b.y_min, b.y_max])
	rec.write_meta()
	print(f"session → {rec.dir}", file=sys.stderr)
	fov = getattr(exp._grabber, "fov", None)
	if writer is not None and callable(fov):
		f = fov()
		print(check_disk(rec.dir, f.width_px, f.height_px, fps, writer.bin_px, args.video_minutes), file=sys.stderr)
	print("keys: s start · e/space pause · c catch · m note · q quit", file=sys.stderr)


def _loop(exp, tap, rec, protocol, keys, writer, args) -> None:
	t0 = last = time.perf_counter()
	run_s = 0.0
	budget = args.video_minutes * 60.0
	while True:
		for k in keys.poll():
			if k == "q":
				return
			_key(exp, rec, k)
		now = time.perf_counter()
		exp._step_sim_gantry(now - last, now - t0)
		running = exp.trial.phase == TrialPhase.running
		run_s += (now - last) if running else 0.0
		last = now
		tap.recording = running and run_s < budget
		delivered = exp.chase_feed_loop()
		rec.telemetry(telemetry_row(exp, exp.last_scene, exp.chase.last_decision, protocol.segment, delivered is not None))
		for ns, name, detail in protocol.drain_events():
			rec.event("protocol", name, detail, ns)
		if args.duration and now - t0 > args.duration:
			return
		time.sleep(0.001)


def _key(exp, rec, k: str) -> None:
	labels = {"s": "start", "e": "pause", " ": "pause", "c": "catch", "m": "note"}
	if k not in labels:
		return
	if k == "s":
		exp.on_operator_key("s")
	elif k in ("e", " "):
		exp.on_operator_key("e")
		exp._gantry.stop()
	scene = exp.last_scene
	detail = {}
	if scene is not None and scene.ferret.valid:
		detail = {"ferret": [round(scene.ferret.x_mm, 1), round(scene.ferret.y_mm, 1)]}
	rec.event("operator", labels[k], detail)
	print(f"[{labels[k]}]", file=sys.stderr)


def _close(rec, writer, tap, exp) -> None:
	extra = {"grabbed_frames": tap.grabbed, "stale_stops": exp.chase.stale_stops}
	if writer is not None:
		writer.close()
		extra.update(video_frames=writer.written, video_dropped=writer.dropped, video_shape=writer.shape)
	rec.close(**extra)
	print(
		f"saved {rec.rows} telemetry rows, {extra.get('video_frames', 0)} frames "
		f"({extra.get('video_dropped', 0)} dropped) → {rec.dir}\n"
		f"analyze: PYTHONPATH=src python -m characterize.analyze {rec.dir}",
		file=sys.stderr,
	)


if __name__ == "__main__":
	main()
