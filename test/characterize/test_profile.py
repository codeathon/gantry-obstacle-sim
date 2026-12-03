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
