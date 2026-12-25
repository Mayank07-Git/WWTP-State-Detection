"""
Tests for cycle_table.py.  Run them with:  python -m pytest ai
"""
import pandas as pd
from cycle_table import cycle_numbers, cycles_for_lane


def fake_lane(phases):
    """A tiny plant table for lane 1: air blows only when the phase is 1."""
    index = pd.date_range("2025-10-01", periods=len(phases), freq="1min", tz="UTC")
    return pd.DataFrame({
        "bl1_phase": phases,
        "bl1_air": [2000.0 if p == 1 else 0.0 for p in phases],
        "bl1_nh4": 1.0, "bl1_no3": 4.0, "bl1_o2": 2.0, "bl1_o2_set": 2.0, "bl1_temp": 15.0,
        "inflow": 100.0, "inflow_nh4": 40.0,
    }, index=index)


def test_a_new_cycle_starts_when_the_air_switches_on():
    phase = pd.Series([2, 2, 1, 1, 2, 1, 2])
    assert cycle_numbers(phase).tolist() == [0, 0, 1, 1, 1, 2, 2]


def test_three_full_cycles_are_found():
    # 10 min off, then 3 cycles of 50 min on + 40 min off, then 5 min of an unfinished cycle
    phases = [2] * 10 + ([1] * 50 + [2] * 40) * 3 + [1] * 5
    cycles = cycles_for_lane(fake_lane(phases), "bl1")
    assert len(cycles) == 3                          # the unfinished cycle is dropped
    assert cycles["on_min"].tolist() == [50, 50, 50]
    assert cycles["off_min"].tolist() == [40, 40, 40]
    assert cycles["ok"].all()


def test_air_in_the_off_phase_is_caught():
    # the same cycles, but the air blows in the OFF phase (like the swapped phase in summer 2026)
    phases = [2] * 10 + ([1] * 50 + [2] * 40) * 3 + [1] * 5
    plant = fake_lane(phases)
    plant["bl1_air"] = [0.0 if p == 1 else 2000.0 for p in phases]
    cycles = cycles_for_lane(plant, "bl1")
    assert not cycles["ok"].any()