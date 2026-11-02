"""
Load the Klärwerk dataset (Aug 2025 - Mar 2026, 1-minute values) and add data-quality flags.

Findings from the first inspection (see report):
  - timestamps are UTC, 1-minute grid
  - each monthly export repeats its first minute -> 7 duplicate timestamps
  - one real gap: 2026-03-29 23:00 -> 2026-03-30 00:19 UTC (rows missing)
  - NO empty cells: gaps were forward-filled before export -> frozen values must be detected
  - 2025-08-15 20:43 -> 2025-08-16 09:53 UTC: all signals frozen (logging outage, filled)
  - temperature drops to exactly 0.0 for a few minutes about twice a month (probe maintenance?)
  - inflow NH4 = 0.0 on 2026-03-09 and 2026-03-27 (analyzer maintenance?)
  - lane-1 nitrate = 0.0 for long stretches (2025-08-02..04, late Oct to Nov) -> analyzer fault

Usage:
    from load_data import load
    df, flags = load("data/raw.csv")
"""
from pathlib import Path
import numpy as np
import pandas as pd

# German names -> meaning (units: please confirm with Prof. Kern)
SIGNALS = {
    "zulauf_nh4":      "Inflow ammonium NH4-N [mg/L]",
    "zulauf_menge":    "Inflow volume flow [unit to confirm: m3/h or L/s]",
    "bl1_phase_soll":  "Lane 1 phase command: 1 = aerated (nitrification), 2 = not aerated (denitrification)",
    "bl1_no3nitri":    "Lane 1 nitrate NO3-N [mg/L]",
    "bl1_nh4nitri":    "Lane 1 ammonium NH4-N [mg/L]",
    "bl1_o2":          "Lane 1 dissolved oxygen [mg/L]",
    "bl1_o2_soll":     "Lane 1 DO setpoint [mg/L]",
    "bl1_temp":        "Lane 1 water temperature [degC]",
    "bl2_phase_soll":  "Lane 2 phase command (as lane 1)",
    "bl2_no3nitri":    "Lane 2 nitrate NO3-N [mg/L]",
    "bl2_nh4nitri":    "Lane 2 ammonium NH4-N [mg/L]",
    "bl2_o2":          "Lane 2 dissolved oxygen [mg/L]",
    "bl2_o2_soll":     "Lane 2 DO setpoint [mg/L]",
    "bl2_temp":        "Lane 2 water temperature [degC]",
}

# physical limits for this plant (values outside = invalid)
LIMITS = {
    "zulauf_nh4": (0.5, 150), "zulauf_menge": (1, 5000),
    "bl1_no3nitri": (0.05, 40), "bl2_no3nitri": (0.05, 40),
    "bl1_nh4nitri": (0, 40), "bl2_nh4nitri": (0, 40),
    "bl1_o2": (0, 6), "bl2_o2": (0, 6),
    "bl1_temp": (2, 35), "bl2_temp": (2, 35),
}

# a real analyzer value never stays exactly constant this long (minutes),
# EXCEPT ammonium at its detection floor (~0.1), handled separately
FROZEN_MIN = {"zulauf_nh4": 240, "zulauf_menge": 60, "bl1_no3nitri": 240, "bl2_no3nitri": 240,
              "bl1_o2": 240, "bl2_o2": 240, "bl1_temp": 2880, "bl2_temp": 2880}


def run_length(s: pd.Series) -> pd.Series:
    """For every value: length (in samples) of the run of identical values it belongs to."""
    rid = s.ne(s.shift()).cumsum()
    return s.groupby(rid).transform("size")


def load(path="data/raw.csv"):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()

    # regular 1-minute grid; missing rows become NaN
    grid = pd.date_range(df.index.min(), df.index.max(), freq="1min")
    df = df.reindex(grid)
    df.index.name = "timestamp"

    # whole-plant logging outage (all signals frozen, found by inspection)
    outage = (df.index >= "2025-08-15 20:43:00+00:00") & (df.index <= "2025-08-16 09:58:00+00:00")
    return apply_rules(df, outage)


def apply_rules(df: pd.DataFrame, outage=None):
    """The cleaning rules. Used offline (whole file) AND online (last 24 h from OPC UA)."""
    flags = pd.DataFrame("ok", index=df.index, columns=df.columns)
    flags[df.isna()] = "missing"
    if outage is not None:
        flags.loc[outage, :] = "logging_outage"

    for c, (lo, hi) in LIMITS.items():
        bad = (df[c] < lo) | (df[c] > hi)
        flags.loc[bad & flags[c].eq("ok"), c] = "out_of_range"

    for c, n in FROZEN_MIN.items():
        fr = run_length(df[c]) >= n
        if c.endswith("_o2"):
            fr &= df[c] > 0  # DO = 0 for a long time is real (no aeration), not a frozen probe
        flags.loc[fr & flags[c].eq("ok"), c] = "frozen"

    # ammonium sitting at the analyzer floor: keep, but mark (true value is 'at or below ~0.1')
    for c in ["bl1_nh4nitri", "bl2_nh4nitri"]:
        floor = (df[c] <= 0.1) & (run_length(df[c]) >= 60)
        flags.loc[floor & flags[c].eq("ok"), c] = "at_floor"

    clean = df.copy()
    for c in df.columns:
        clean.loc[~flags[c].isin(["ok", "at_floor"]), c] = np.nan
    return clean, flags


def phase_episodes(phase: pd.Series) -> pd.DataFrame:
    """One row per phase episode: start, end, phase, duration in minutes."""
    p = phase.dropna()
    rid = p.ne(p.shift()).cumsum()
    g = p.groupby(rid)
    return pd.DataFrame({"start": g.apply(lambda s: s.index[0]),
                         "end": g.apply(lambda s: s.index[-1]),
                         "phase": g.first(), "minutes": g.size()}).reset_index(drop=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    clean, flags = load(root / "data" / "raw.csv")
    counts = flags.apply(lambda c: c.value_counts()).fillna(0).astype(int).T
    print(counts)
    clean.to_csv(root / "outputs" / "clean_1min.csv.gz", compression="gzip")
    flags.to_csv(root / "outputs" / "flags_1min.csv.gz", compression="gzip")
