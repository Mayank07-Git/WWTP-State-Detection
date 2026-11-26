"""
Merge the second data delivery (WISKI export, Aug 2025 - Sep 2026) with the first one.

Inputs (put them in data/):
  data/wiski_anonym/YYYY_MM_BL1.csv, ..._BL2.csv, ..._GBL.csv   second delivery (14 months)
  data/raw.csv                                                   first delivery (Aug 2025 - Mar 2026)

What the check showed (25 Nov 2026):
  - lane signals (phase, NH4, NO3, O2, O2 setpoint, temperature) are 100 % IDENTICAL in both
    deliveries for Aug 2025 - Mar 2026 -> same plant, same sensors, safe to merge
  - NEW in the second delivery: air flow per lane (Luftmenge) and 5 air valve positions (GBL)
  - ONLY in the first delivery: inflow (zulauf_menge) and inflow ammonium (zulauf_nh4),
    so inflow-based KPIs exist for Aug 2025 - Mar 2026 only
  - valves: 1V01 + 1V02 follow lane 1 air (r = 0.92 / 0.88), 1V03 + 1V04 follow lane 2 (r = 0.91 / 0.96),
    1V05 is almost always closed

Output: outputs/merged_1min.csv.gz  (UTC, 1-minute grid, our column names + bl1_air, bl2_air, valve_1v01..05)
Run:    python src/merge_data.py
"""
from pathlib import Path
import glob
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WISKI = ROOT / "data" / "wiski_anonym"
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


if __name__ == "__main__":
    m = merge()
    (ROOT / "outputs").mkdir(exist_ok=True)
    out = ROOT / "outputs" / "merged_1min.csv.gz"   # data/ is read-only in Docker
    m.to_csv(out, compression="gzip")
    print(f"merged: {len(m)} rows, {m.index.min()} -> {m.index.max()}")
    print(f"inflow available until {m['zulauf_menge'].last_valid_index()}")
    print(f"written {out}")
