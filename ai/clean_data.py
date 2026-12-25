"""
clean_data.py

Finds the problems in the minute table and writes them down. Nothing is deleted.

  data/processed/flags.parquet        one word per value: ok, missing, impossible, frozen or floor
  data/processed/plant_clean.parquet  the same table, with impossible and frozen values made empty

Run it with:   python ai/clean_data.py
Test it with:  python -m pytest ai
"""
from pathlib import Path
import pandas as pd

TABLE = Path("data/processed/plant_minutes.parquet")
FLAGS = Path("data/processed/flags.parquet")
CLEAN = Path("data/processed/plant_clean.parquet")

LANES = ["bl1", "bl2"]
SENSORS = ["phase", "air", "nh4", "no3", "o2", "temp", "o2_set"]   # the 7 columns of each lane
FROZEN_MIN = 30        # minutes: NH4, NO3 and O2 all unchanged this long = the data froze
NH4_FLOOR = 0.1        # mg/L: the analyzer can't measure lower; 0.1 means "0.1 or less"

# The values a real sensor can show. Outside these limits a value is impossible.
LIMITS = {
    "air": (0, 3000),      # m3/h; the highest real value is about 2,770
    "nh4": (0.1, 20),      # mg/L; 0.0 is below the analyzer floor
    "no3": (0, 30),        # mg/L
    "o2": (0, 10),         # mg/L
    "temp": (1, 35),       # deg C; the water in a running tank is never 0 deg C
}


def find_impossible(values, low, high):
    """True where a value exists but lies outside low..high."""
    return values.notna() & ~values.between(low, high)


def find_frozen(table, columns, min_minutes):
    """True for every minute inside a stretch where ALL these columns keep
    exactly the same value for at least min_minutes minutes in a row."""
    same = table[columns].diff().eq(0).all(axis=1)    # True: nothing changed since the minute before
    stretch = (~same).cumsum()                         # a new number each time something changes
    length = same.groupby(stretch).transform("size")   # how many minutes each stretch lasts
    return length >= min_minutes


def stretches(mask):
    """A small table: start, end and length of every stretch where mask is True."""
    run = (mask != mask.shift()).cumsum()              # the same numbering trick as above
    times = mask.index.to_series()
    table = times[mask].groupby(run[mask]).agg(["min", "max", "size"])
    return table.set_axis(["start", "end", "minutes"], axis=1).reset_index(drop=True)


def flag_lane(plant, lane):
    """One word per value for one lane. Later rules overwrite earlier ones:
    ok -> floor -> frozen -> impossible -> missing."""
    columns = [f"{lane}_{s}" for s in SENSORS]
    flags = pd.DataFrame("ok", index=plant.index, columns=columns)
    frozen = find_frozen(plant, [f"{lane}_nh4", f"{lane}_no3", f"{lane}_o2"], FROZEN_MIN)

    for s in SENSORS:
        col = f"{lane}_{s}"
        values = plant[col]
        if s == "nh4":
            flags.loc[values <= NH4_FLOOR, col] = "floor"      # real, but means "0.1 or less"
        flags.loc[frozen, col] = "frozen"                      # the whole lane froze: every column
        if s in LIMITS:
            low, high = LIMITS[s]
            flags.loc[find_impossible(values, low, high), col] = "impossible"
        flags.loc[values.isna(), col] = "missing"
    return flags


def main():
    plant = pd.read_parquet(TABLE)
    flags = pd.concat([flag_lane(plant, lane) for lane in LANES], axis=1)   # lane 1 and 2 side by side

    # The clean table: the same values, but impossible and frozen ones become empty
    bad = flags.isin(["impossible", "frozen"])
    clean = plant.copy()
    clean[flags.columns] = plant[flags.columns].mask(bad)    # mask = make empty where bad is True

    FLAGS.parent.mkdir(parents=True, exist_ok=True)
    flags.to_parquet(FLAGS)
    clean.to_parquet(CLEAN)
    print(f"Saved {FLAGS} and {CLEAN}\n")

    print("How many values got each flag:")
    counts = flags.apply(pd.Series.value_counts).fillna(0).astype(int)
    print(counts.T.to_string(), "\n")                          # .T: one row per column

    for lane in LANES:
        print(f"Frozen stretches in {lane}:")
        print(stretches(flags[f"{lane}_o2"] == "frozen").to_string(), "\n")


# Run main() only when you start this file yourself, NOT when a test imports it
if __name__ == "__main__":
    main()