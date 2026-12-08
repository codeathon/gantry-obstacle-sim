"""Calibration + tracking check, run inside a Session's loop.

Every run re-measures the Sphero's aim (it changes every connect); the speed table comes
from config/sphero_calibration.json unless this is the first run or --calibrate.
"""

from __future__ import annotations

import dataclasses

from prey_eval.errors import Abort
from sphero.calibrate_run import FULL_LEVELS, QUICK_UNITS, SquareCalibrator
from sphero.calibration import Calibration, calibration_problems, fit_calibration, load_calibration, save_calibration
from sphero.check import check_tracking


class CalibrationPhase:
	def __init__(self, session) -> None:
		self.s = session

	def run(self) -> None:
		s, r, o = self.s, self.s.rig, self.s.o
		stored = load_calibration(r.sphero.name, o.cal_path)
		if stored is not None and calibration_problems(stored, True):
			# Why: an older build saved implausible fits; redo a full one rather than reuse it.
			s.event("session", "stored_calibration_ignored", problems=calibration_problems(stored, True))
			stored = None
		full = o.full_calibration or stored is None
		# Why one quick level at ~300 mm/s: enough to re-measure the aim and spot speed drift.
		quick = (min(120, max(30, stored.units_for(300.0))),) if stored else (QUICK_UNITS,)
		levels = (o.cal_levels or FULL_LEVELS) if full else quick
		cal = SquareCalibrator(r.sphero, levels, s.walls, s.caps)
		s.event("session", "calibration_start", full=full, levels=list(levels))
		s.run_until(lambda tk: cal.update(tk.t, tk.me, tk.new_frame, tk.ferret, tk.toy), 30.0 * len(levels))
		if cal.error:
			raise Abort(cal.error)
		# Why optional: the check asks whether the chase stack takes the ball for a ferret;
		# in prey mode the ball is the toy and that detector is told to ignore it.
		check = getattr(o, "tracking_check", True)
		still: list = []
		if check:
			s.run_for(o.still_s, lambda tk: still.append(tk.ferret) if tk.new_frame else None)
		fade = self._time_to_fade() if check else None
		fit = fit_calibration(cal.legs, r.sphero.name, r.sphero.model)
		bad = calibration_problems(fit, full)
		if bad:
			s.event("session", "calibration_rejected", problems=bad)
			raise Abort("calibration rejected (not saved): " + "; ".join(bad) + ". Usually the ball was "
				"against a wall or the camera lost it. Put it near the middle, clear of the toy, and run "
				"again with --calibrate.")
		s.cal = fit if full else stored.with_heading(fit)
		if full and stored is not None:
			# Why: a fresh fit has the same aim bias; keep the trim learned for it.
			s.cal = dataclasses.replace(s.cal, heading_trim_deg=stored.heading_trim_deg)
		if full:
			save_calibration(fit, o.cal_path)
		self._apply(fit, stored, full)
		if check:
			self._check(cal.legs, still, fade)

	def _time_to_fade(self) -> float | None:
		"""Parked ball: seconds until the chase stack's detector loses it (None = still seen
		after fade_max_s). Why: it learns everything into its background, ferrets included."""
		s = self.s
		t0, lost = s.rig.now() - s.o.still_s, []

		def watch(tk) -> bool:
			if tk.new_frame and tk.ferret is None:
				lost.append(tk.t)
			return bool(lost) or tk.t - t0 > s.o.fade_max_s
		s.run_until(watch, s.o.fade_max_s + 1.0)
		return round(lost[0] - t0, 3) if lost else None

	def _apply(self, fit: Calibration, stored: Calibration | None, full: bool) -> None:
		s = self.s
		c = s.cal
		# Why: the measured top speed and accel are the Sphero's real caps on this floor.
		s.caps = dataclasses.replace(s.caps, max_speed_mm_s=c.max_speed_mm_s, measured=True,
			max_accel_mm_s2=c.max_accel_mm_s2 or s.caps.max_accel_mm_s2)
		drift = None
		if not full and fit.speed_table and stored.speed_table:
			u, v = fit.speed_table[0]
			want = _interp(stored.speed_table, u)
			drift = round(v / want, 3) if want else None
		s.res.calibration = c
		s.event("session", "calibrated", heading_zero_deg=round(c.heading_zero_deg, 1),
			handedness=c.handedness, residual_deg=round(fit.residual_deg, 1), speed_vs_stored=drift,
			max_speed_mm_s=round(c.max_speed_mm_s), max_accel_mm_s2=c.max_accel_mm_s2)

	def _check(self, legs, still, fade) -> None:
		s = self.s
		chk = check_tracking(still, legs, s.o.stripe_pitch_mm, lone_blob_rule=s.rig.meta.get("lone_blob_is_toy", True))
		chk.fade_s = fade
		s.res.check = chk
		s.event("session", "tracking_check", ok=chk.ok, problems=chk.problems, fade_s=fade)
		if not chk.ok and s.o.strict_check:
			raise Abort("tracking check failed: " + "; ".join(chk.problems))


def _interp(table, u: float) -> float | None:
	pts = [(0, 0.0)] + list(table)
	for (u0, v0), (u1, v1) in zip(pts, pts[1:]):
		if u <= u1:
			return v0 + (v1 - v0) * (u - u0) / max(u1 - u0, 1e-9)
	return pts[-1][1]
