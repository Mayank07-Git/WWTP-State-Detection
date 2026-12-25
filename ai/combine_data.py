"""
combine_data.py

Joins ALL the professor's files into ONE table, one row per minute.

  New monthly files (Aug 2025 to Sep 2026): lane 1, lane 2 and the 5 valves.
  First big file    (Aug 2025 to Mar 2026): the inflow, plus the SAME lane
                    sensors under older names. We use those to fill the
                    minutes that the new files are missing.

Run it with:  python ai/combine_data.py
"""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")                                   # the original files, never changed
OUT = Path("data/processed/plant_minutes.parquet")       # the combined table we create
FIRST_FILE = RAW / "Gesamtdaten_Klaerwerk_2025_08_bis_2026_03.csv"


def lane_names(lane):
    """New files: the professor's column names for one lane, and our short names."""
    return {
        f"BL{lane}_AA00_Phase": f"bl{lane}_phase",        # 1 = air on, 2 = air off
        f"BL{lane}_AA00_Luftmenge": f"bl{lane}_air",      # air flow
        f"BL{lane}_NI01_NH4N": f"bl{lane}_nh4",           # ammonium in the tank, mg/L
        f"BL{lane}_NI01_NO3N": f"bl{lane}_no3",           # nitrate in the tank, mg/L
        f"BL{lane}_NI01_O2_Ist": f"bl{lane}_o2",          # measured oxygen, mg/L
        f"BL{lane}_NI01_Temp": f"bl{lane}_temp",          # water temperature, deg C
        f"BL{lane}_NI01_O2_Soll": f"bl{lane}_o2_set",     # oxygen setpoint, mg/L
    }


def first_file_names(lane):
    """First file: its older names for the SAME lane sensors, and our short names."""
    return {
        f"bl{lane}_phase_soll": f"bl{lane}_phase",        # same sensor as BL{lane}_AA00_Phase
        f"bl{lane}_no3nitri": f"bl{lane}_no3",            # same sensor as BL{lane}_NI01_NO3N
        f"bl{lane}_nh4nitri": f"bl{lane}_nh4",            # same sensor as BL{lane}_NI01_NH4N
        f"bl{lane}_o2": f"bl{lane}_o2",                   # same sensor as BL{lane}_NI01_O2_Ist
        f"bl{lane}_o2_soll": f"bl{lane}_o2_set",          # same sensor as BL{lane}_NI01_O2_Soll
        f"bl{lane}_temp": f"bl{lane}_temp",               # same sensor as BL{lane}_NI01_Temp
    }


RENAME = {}                                              # name changes for the new files
RENAME.update(lane_names(1))
RENAME.update(lane_names(2))
for v in range(1, 6):                                    # the 5 air valves, opening in %
    RENAME[f"BL0_LV01_Ventil_1V0{v}"] = f"valve_{v}"

FIRST_RENAME = {                                         # name changes for the first file
    "zulauf_menge": "inflow",                            # only the first file has this
    "zulauf_nh4": "inflow_nh4",                          # only the first file has this
}
FIRST_RENAME.update(first_file_names(1))
FIRST_RENAME.update(first_file_names(2))

# The 12 lane columns that BOTH sources have (6 per lane)
TWINS = list(first_file_names(1).values()) + list(first_file_names(2).values())


def read_one(path):
    """Read one CSV file, with the time as the row label."""
    table = pd.read_csv(path, parse_dates=["timestamp"])
    return table.set_index("timestamp")


def read_kind(kind):
    """Read all monthly files of one kind (BL1, BL2 or GBL) and stack them in time order."""
    files = sorted(RAW.glob(f"20??_??_{kind}.csv"))     # e.g. 2025_08_BL1.csv, 2025_09_BL1.csv, ...
    table = pd.concat([read_one(path) for path in files])
    twice = table.index.duplicated(keep="last")          # True for the earlier copy of a repeated minute
    print(f"{kind}: {len(files)} files, {twice.sum()} repeated minutes removed")
    return table[~twice]                                 # ~ means "not": keep the rows that are not repeated


def main():
    # 1. New files: stack the months, put the three kinds side by side, use our short names
    plant = read_kind("BL1").join([read_kind("BL2"), read_kind("GBL")], how="outer")
    plant = plant.rename(columns=RENAME)

    # 2. First file: read it, remove its 7 repeated minutes, give it the SAME short names
    first = read_one(FIRST_FILE)
    first = first[~first.index.duplicated(keep="first")]
    first = first.rename(columns=FIRST_RENAME)

    # 3. Check: each twin column must agree wherever both sources have a value
    print("\nCheck, first file against new files:")
    for col in TWINS:
        old = first[col].reindex(plant.index)            # first-file values, lined up on our minutes
        new = plant[col]
        both = old.notna() & new.notna()                 # minutes where both have a value
        same = (old[both] == new[both]).mean()
        print(f"  {col:<12} agree in {same:.1%} of {both.sum():,} shared minutes")

    # 4. Make sure every minute has a row; a missing minute becomes an empty row
    every_minute = pd.date_range(plant.index.min(), plant.index.max(), freq="1min")
    missing = every_minute.difference(plant.index)
    plant = plant.reindex(every_minute)
    plant.index.name = "timestamp"
    print(f"\nMissing minutes filled with empty rows: {len(missing)}")

    # 5. Add the inflow, which only the first file has
    plant = plant.join(first[["inflow", "inflow_nh4"]], how="left")

    # 6. Fill holes: where a twin column is empty, take the first file's value
    filled = 0
    for col in TWINS:
        empty_before = plant[col].isna().sum()
        plant[col] = plant[col].fillna(first[col])       # only empty cells change
        filled += empty_before - plant[col].isna().sum()
    print(f"Empty values filled from the first file: {filled}")

    # 7. Save as Parquet: small, fast, and it keeps the dates and number types
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plant.to_parquet(OUT)

    print(f"\nSaved {OUT}: {len(plant):,} rows x {len(plant.columns)} columns, "
          f"{plant.index.min():%Y-%m-%d} to {plant.index.max():%Y-%m-%d}")
    print("\nEmpty values per column:")
    print(plant.isna().sum().to_string())


main()