"""Capture → retrack → analyse, plus a short --sim rig run.

Why: the on-disk format is the contract between the rig and the analysis;
these tests write it for real and read it back.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest

from basler.types import CameraFrame
from characterize.analyze import build_profile, main as analyze_main, session_raw
from characterize.recorder import TELEMETRY_COLUMNS, SessionRecorder
from characterize.synthetic import FerretModel, write_session
from characterize.video import FrameWriter, TapGrabber

pytest.importorskip("cv2")


class _Frames:
	"""Fake Ace: yields n 8×6 frames then nothing."""

	backend = "fake"

	def __init__(self, n: int) -> None:
		self.n = n
		self.i = 0
		self.timeout_ms = 0

	def open(self):
		pass

	def configure(self):
		pass

	def start_grabbing(self):
		pass

	def stop_grabbing(self):
		pass

	def close(self):
		pass

	def retrieve_frame(self):
		if self.i >= self.n:
			return None
		self.i += 1
		px = bytes([self.i % 256]) * 48
		return CameraFrame(self.i, self.i * 1000, time.time_ns(), 8, 6, px, grab_ok=True)


def test_tap_records_every_frame_only_while_recording(tmp_path):
	rec = SessionRecorder(tmp_path, "t", {})
	writer = FrameWriter(rec.dir, bin_px=2)
	tap = TapGrabber(_Frames(50), writer)
	tap.recording = True
	tap.start_grabbing()
	deadline = time.time() + 5
	while tap.grabbed < 50 and time.time() < deadline:
		time.sleep(0.01)
	tap.recording = False
	tap.stop_grabbing()
	writer.close()
	assert tap.grabbed == 50
	assert writer.written == 50 and writer.shape == (3, 4)
	assert (rec.dir / "frames.u8").stat().st_size == 50 * 12
	rows = (rec.dir / "frames.csv").read_text().strip().splitlines()
	assert len(rows) == 51
	# Why: retrieve_frame hands the tracker only the newest frame, once.
	assert tap.retrieve_frame() is not None and tap.retrieve_frame() is None


def test_recorder_writes_header_and_events(tmp_path):
	rec = SessionRecorder(tmp_path, "proto", {"seed": 4})
	rec.telemetry({"host_ns": 1, "segment": "a"})
	rec.event("protocol", "maneuver", {"kind": "jink"}, 5)
	rec.close(video_frames=0)
	head = (rec.dir / "telemetry.csv").read_text().splitlines()[0].split(",")
	assert head == TELEMETRY_COLUMNS
	assert "maneuver" in (rec.dir / "events.csv").read_text()
	meta = json.loads((rec.dir / "meta.json").read_text())
	assert meta["seed"] == 4 and meta["telemetry_rows"] == 1


def _shuttle(v=900.0, T=30.0, dt=0.005):
	rng = np.random.default_rng(0)
	ev, xs, vs = [], [], []
	x, s, tn = 1000.0, 1.0, 2.0
	for t in np.arange(0, T, dt):
		if t > tn:
			s, tn = -s, t + rng.uniform(1.2, 2.5)
			ev.append(float(t))
		s = -1.0 if x > 1700 else (1.0 if x < 300 else s)
		x += s * v * dt
		xs.append(x)
		vs.append(s * v)

	def toy(t):
		i = min(int(round(t / dt)), len(xs) - 1)
		return xs[i], 620 + 300 * math.sin(t * 0.9), vs[i], 270 * math.cos(t * 0.9)

	return toy, ev


def test_video_session_recovers_planted_ferret(tmp_path):
	# Why: full path — rendered Mono8 → median bg → blobs → mm → SG → metrics.
	m = FerretModel(vmax_mm_s=1100, amax_mm_s2=6000, reaction_s=0.12, lead_s=0.15, lunge_mm=400, stalk_mm_s=700)
	toy, ev = _shuttle()
	d = write_session(tmp_path, m, toy, ev, 30.0, fps=200.0, gsd=4.14, w_px=480, h_px=300)
	raw = session_raw(d)
	fs = build_profile([raw])["for_software"]
	assert raw["valid"].mean() > 0.6
	assert fs["ferret_max_speed_mm_s"] == pytest.approx(1100, rel=0.08)
	assert fs["ferret_max_accel_mm_s2"] == pytest.approx(6000, rel=0.35)
	assert fs["ferret_reaction_latency_s"] == pytest.approx(0.12, abs=0.05)
	# Why: tracks.csv body length comes from blob moments of a 380 mm ellipse.
	tracks = (d / "tracks.csv").read_text().splitlines()
	assert len(tracks) == 30 * 200 + 1


def test_analyze_cli_writes_profile_and_report(tmp_path):
	m = FerretModel(vmax_mm_s=900, amax_mm_s2=5000, reaction_s=0.1, lead_s=0.1, lunge_mm=400, stalk_mm_s=600)
	toy, ev = _shuttle(T=8.0)
	d = write_session(tmp_path, m, toy, ev, 8.0, fps=100.0, gsd=4.14, w_px=480, h_px=300)
	out = tmp_path / "profile.json"
	prof = analyze_main([str(d), "--out", str(out)])
	loaded = json.loads(out.read_text())
	assert set(loaded["for_software"]) == set(prof["for_software"])
	assert (tmp_path / "profile.md").read_text().startswith("# Ferret profile")
	assert loaded["sessions"][0]["ground_truth"]["vmax_mm_s"] == 900


def test_sim_rig_run_records_a_session(tmp_path):
	from characterize.run import main as run_main

	d = run_main(["--sim", "--protocol", "random_walk", "--duration", "4", "--autostart", "--out", str(tmp_path), "--seed", "1"])
	meta = json.loads((d / "meta.json").read_text())
	assert meta["video_frames"] > 100
	assert meta["telemetry_rows"] > 100
	assert "start" in (d / "events.csv").read_text()


def test_small_target_needs_lower_area_floor(tmp_path):
	# Why: a Sphero Bolt (~73 mm ball) is below the ferret-sized default floor.
	m = FerretModel(vmax_mm_s=900, amax_mm_s2=5000, reaction_s=0.1, lead_s=0.0, lunge_mm=400, stalk_mm_s=600,
		body_len_mm=75, body_w_mm=73)
	toy, ev = _shuttle(T=6.0)
	d = write_session(tmp_path, m, toy, ev, 6.0, fps=90.0, gsd=4.14, w_px=480, h_px=300)
	assert session_raw(d)["valid"].mean() < 0.05
	assert session_raw(d, retrack_video=True, area_mm2=(1500.0, 120000.0))["valid"].mean() > 0.6
