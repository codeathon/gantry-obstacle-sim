"""Real spherov2 driver path with the BLE layer faked: newest command wins, Mini class by name."""

from __future__ import annotations

import sys
import time
import types

import pytest

from sphero import real


class _FakeToy:
	name = "SM-6399"
	toy_type = types.SimpleNamespace(display_name="Sphero Mini")

	def get_battery_percentage(self):
		return 87


class _Util:
	rolls: list = []

	@staticmethod
	def roll_start(toy, heading, speed):
		time.sleep(0.02)  # Why: a BLE round trip
		_Util.rolls.append((heading, speed))

	@staticmethod
	def roll_stop(toy, heading, rev):
		_Util.rolls.append((heading, 0))

	@staticmethod
	def set_main_led(toy, r, g, b, is_user_color=False):
		return None


class _Edu:
	def __init__(self, toy):
		self.toy = toy

	def __enter__(self):
		return self

	def __exit__(self, *a):
		return None


def test_worker_sends_latest_command_and_reads_battery(monkeypatch) -> None:
	monkeypatch.setattr(real, "_import_spherov2", lambda: (None, _Edu, _Util))
	monkeypatch.setattr(real, "find_sphero", lambda name, timeout: _FakeToy())
	_Util.rolls = []
	d = real.Spherov2Driver("sm6399")
	d.connect()
	assert d.model == "Sphero Mini" and d.name == "SM-6399" and d.battery_pct() == 87
	for h in range(0, 50, 5):
		d.roll(h, 40)  # Why: posted faster than BLE can send; most must be dropped
	time.sleep(0.2)
	d.close()
	assert (45, 40) in _Util.rolls
	assert len([r for r in _Util.rolls if r[1] == 40]) < 10
	assert _Util.rolls[-1][1] == 0


def test_mini_class_from_name_with_or_without_hyphen() -> None:
	pytest.importorskip("spherov2")
	assert real._toy_class("SM-6399").toy_type.display_name == "Sphero Mini"
	assert real._toy_class("sm6399").toy_type.display_name == "Sphero Mini"
	assert real._norm("SM-6399") == real._norm("sm6399")
	assert "spherov2" in sys.modules
