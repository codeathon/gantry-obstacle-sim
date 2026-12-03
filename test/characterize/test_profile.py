"""The shipped lab profile loads and stays physically sensible.

Why: the chase policy and adversary tests read these numbers; a bad rebuild
(units, wrong percentile) should fail here, not on the rig.
"""

from __future__ import annotations

from characterize.profile import load_profile


def test_bands_load_and_order():
	young = load_profile(age_pnd=33)
	mid = load_profile(age_pnd=40)
	assert young.label.startswith("P30-35")
	assert mid.label.startswith("P36-42")
	# Why: kits speed up a lot between P31 and P39 in every animal recorded.
	assert mid.max_speed_mm_s > young.max_speed_mm_s


def test_values_are_plausible_for_kits():
	for age in (33, 40, 46):
		p = load_profile(age_pnd=age)
		assert 100 < p.max_speed_mm_s < 2000
		assert p.max_speed_mm_s <= p.peak_speed_mm_s
		assert 500 < p.max_accel_mm_s2 < 20000
		assert 50 < p.capture_radius_mm < 300


def test_worst_case_dominates_bands():
	w = load_profile(worst_case=True)
	for age in (40, 46):
		p = load_profile(age_pnd=age)
		assert w.max_speed_mm_s >= p.max_speed_mm_s
		assert w.peak_speed_mm_s >= p.peak_speed_mm_s


def test_no_data_age_falls_back_to_nearest_band():
	p = load_profile(age_pnd=55)
	assert "no P50+ data" in p.label


def test_chase_gaps_come_from_the_profile():
	from simulation.config import load_sim_config

	cfg = load_sim_config()
	assert cfg.ferret.label == "worst_case_kit"
	# Why: stay outside where it catches from; hover about one lunge away.
	assert cfg.chase.min_gap_mm == cfg.ferret.capture_radius_mm
	assert cfg.chase.preferred_gap_mm == cfg.ferret.lunge_distance_mm
	assert cfg.chase.threat_distance_mm == cfg.ferret.lunge_distance_mm
	assert cfg.chase.creep_distance_mm == 2 * cfg.ferret.lunge_distance_mm


def test_synthetic_ferret_and_protocols_use_the_profile():
	from characterize.protocols import ProtocolParams
	from characterize.synthetic import FerretModel

	w = load_profile(worst_case=True)
	m = FerretModel.from_profile(w)
	assert (m.vmax_mm_s, m.amax_mm_s2, m.lunge_mm) == (w.peak_speed_mm_s, w.max_accel_mm_s2, w.lunge_distance_mm)
	# Why: unmeasured → hardest adversary, never a flattering guess.
	assert m.reaction_s == 0.0 and m.lead_s == 0.0
	p = ProtocolParams()
	assert (p.contact_mm, p.trigger_mm) == (w.capture_radius_mm, w.lunge_distance_mm)
