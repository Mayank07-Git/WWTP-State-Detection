"""
STEP 1 - DATA: merge the two deliveries and clean them.

  Delivery 1  data/raw.csv                  Aug 2025 - Mar 2026, 2 lanes + inflow
  Delivery 2  data/wiski_anonym/*.csv       Aug 2025 - Sep 2026, 2 lanes + air flow + valves (no inflow)
  On the overlap both deliveries are 100 % identical -> safe to merge (checked in merge()).

Cleaning rules (apply_rules, used offline AND online): bad values are FLAGGED and set to NaN,
never deleted, so the 1-minute grid stays regular and every decision is traceable.
  missing / logging_outage / out_of_range / frozen  -> NaN
  at_floor (NH4 <= 0.1 for >= 60 min)               -> kept (analyser minimum, real low value)

Run:  python src/data.py
Out:  outputs/clean_1min.csv.gz, outputs/flags_1min.csv.gz   (delivery 1, used by the SOM part)
      outputs/merged_1min.csv.gz                              (14 months, if delivery 2 is present)
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
WISKI = ROOT / "data" / "wiski_anonym"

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


# ---------------------------------------------------------------- merge (delivery 1 + 2)
RENAME = {
    "BL1_AA00_Phase": "bl1_phase_soll", "BL1_AA00_Luftmenge": "bl1_air", "BL1_NI01_NH4N": "bl1_nh4nitri",
    "BL1_NI01_NO3N": "bl1_no3nitri", "BL1_NI01_O2_Ist": "bl1_o2", "BL1_NI01_Temp": "bl1_temp",
    "BL1_NI01_O2_Soll": "bl1_o2_soll",
    "BL2_AA00_Phase": "bl2_phase_soll", "BL2_AA00_Luftmenge": "bl2_air", "BL2_NI01_NH4N": "bl2_nh4nitri",
    "BL2_NI01_NO3N": "bl2_no3nitri", "BL2_NI01_O2_Ist": "bl2_o2", "BL2_NI01_Temp": "bl2_temp",
    "BL2_NI01_O2_Soll": "bl2_o2_soll",
    **{f"BL0_LV01_Ventil_1V0{i}": f"valve_1v0{i}" for i in range(1, 6)},
}


def read_part(kind: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(WISKI / f"*_{kind}.csv")))
    if not files:
        raise SystemExit(f"no {kind} files in {WISKI} - unzip wiski_anonym.zip into the data folder")
    df = pd.concat([pd.read_csv(f) for f in files])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.drop_duplicates("timestamp").set_index("timestamp").sort_index()   # month files overlap by 1 minute


def merge() -> pd.DataFrame:
    new = read_part("BL1").join(read_part("BL2"), how="outer").join(read_part("GBL"), how="outer")
    new = new.rename(columns=RENAME)
    old = pd.read_csv(ROOT / "data" / "raw.csv")
    old["timestamp"] = pd.to_datetime(old["timestamp"], utc=True)
    old = old.drop_duplicates("timestamp").set_index("timestamp").sort_index()

    # safety check: the shared lane signals must agree where both deliveries exist
    both = old.join(new, how="inner", rsuffix="_new")
    for c in ["bl1_nh4nitri", "bl2_nh4nitri", "bl1_phase_soll", "bl2_o2"]:
        diff = (both[c] - both[c + "_new"]).abs().max()
        if diff > 1e-6:
            raise SystemExit(f"deliveries disagree on {c} (max diff {diff}) - check the files before merging")

    merged = new.join(old[["zulauf_nh4", "zulauf_menge"]], how="left")   # inflow only Aug 2025 - Mar 2026
    merged = merged[merged.index < "2026-10-01"]                         # drop the single 1 Oct 00:00 row
    order = ["zulauf_nh4", "zulauf_menge"] + [c for c in RENAME.values() if c in merged.columns]
    return merged[order]


def load_merged() -> pd.DataFrame:
    """Merged 14 months (outputs/merged_1min.csv.gz) + small fixes: valves > 100 % and phase 0 -> NaN."""
    m = pd.read_csv(ROOT / "outputs" / "merged_1min.csv.gz", index_col=0, parse_dates=True)
    for v in [c for c in m.columns if c.startswith("valve")]:
        m.loc[m[v] > 100, v] = np.nan                    # valve positions above 100 % are errors
    for ln in ("bl1", "bl2"):
        m.loc[m[f"{ln}_phase_soll"] == 0, f"{ln}_phase_soll"] = np.nan   # phase 0 = undefined
    return m


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    clean, flags = load(ROOT / "data" / "raw.csv")
    print(flags.apply(lambda c: c.value_counts()).fillna(0).astype(int).T)
    clean.to_csv(OUT / "clean_1min.csv.gz", compression="gzip")
    flags.to_csv(OUT / "flags_1min.csv.gz", compression="gzip")
    if WISKI.exists():
        m = merge()
        m.to_csv(OUT / "merged_1min.csv.gz", compression="gzip")
        print(f"merged: {len(m)} rows, {m.index.min()} -> {m.index.max()}, "
              f"inflow until {m['zulauf_menge'].last_valid_index()}")
    else:
        print("data/wiski_anonym not found -> delivery 2 skipped (air-flow KPIs and 14-month features need it)")
