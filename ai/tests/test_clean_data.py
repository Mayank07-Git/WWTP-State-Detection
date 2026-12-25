"""
Tests for clean_data.py.  Run them with:  python -m pytest ai

Each test builds a tiny fake table, so the tests run in a second
and need none of the professor's data.
"""
import pandas as pd
from clean_data import find_frozen, find_impossible


def minutes(n):
    """n timestamps, one minute apart."""
    return pd.date_range("2026-01-18 18:00", periods=n, freq="1min", tz="UTC")


def test_long_flat_stretch_is_frozen():
    # 10 minutes where the values move, then 40 minutes where nothing changes
    values = [1.0 + i / 10 for i in range(10)] + [2.0] * 40
    table = pd.DataFrame({"nh4": values, "no3": values, "o2": values}, index=minutes(50))
    frozen = find_frozen(table, ["nh4", "no3", "o2"], 30)
    assert not frozen.iloc[:10].any()      # the moving part is NOT frozen
    assert frozen.iloc[10:].all()          # all 40 flat minutes ARE frozen


def test_short_flat_stretch_is_not_frozen():
    # flat for only 20 minutes: that happens in a normal plant
    values = [1.0 + i / 10 for i in range(10)] + [2.0] * 20
    table = pd.DataFrame({"nh4": values, "no3": values, "o2": values}, index=minutes(30))
    assert not find_frozen(table, ["nh4", "no3", "o2"], 30).any()


def test_one_moving_sensor_means_not_frozen():
    # NH4 and O2 stay flat for 40 minutes, but NO3 keeps moving: the data is alive
    flat = [2.0] * 40
    moving = [3.0 + i / 10 for i in range(40)]
    table = pd.DataFrame({"nh4": flat, "no3": moving, "o2": flat}, index=minutes(40))
    assert not find_frozen(table, ["nh4", "no3", "o2"], 30).any()


def test_impossible_temperatures():
    temp = pd.Series([0.0, 11.7, None, 40.0])
    result = find_impossible(temp, 1, 35)
    assert result.tolist() == [True, False, False, True]   # 0 and 40 impossible; empty is not "impossible"