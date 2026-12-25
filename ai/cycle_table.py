"""
cycle_table.py

Builds the CYCLE table: one row per aeration cycle and lane.
A cycle starts when the air switches on (phase 2 -> 1) and lasts until just
before the next switch-on. So one cycle = one air-on phase + one air-off phase.

  data/processed/cycles.parquet   one row per cycle
  data/figures/cycles.png         cycle length, air and nitrification rate over time

It reads the CLEAN table, so frozen and impossible values are already empty.

Run it with:  python ai/cycle_table.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

TABLE = Path("data/processed/plant_clean.parquet")
OUT = Path("data/processed/cycles.parquet")
FIGURES = Path("data/figures")

LANES = ["bl1", "bl2"]
SHORT_MIN = 30         # shorter than 30 minutes: not a real cycle
NONSTOP_MIN = 360      # longer than 6 hours: the air never really switched off
PHASE_OK_PCT = 80      # normally over 90 % of a cycle's air is blown while the phase says "on"


def cycle_numbers(phase):
    """Number the cycles: a new number each time the air switches on (phase 2 -> 1)."""
    switch_on = (phase == 1) & (phase.shift() == 2)
    return switch_on.cumsum()               # 0 before the first switch-on, then 1, 2, 3, ...


def cycles_for_lane(plant, lane):
    """One row per finished cycle for one lane."""
    t = pd.DataFrame({
        "time": plant.index,
        "phase": plant[f"{lane}_phase"],
        "air": plant[f"{lane}_air"] / 60,                            # m3 of air in this minute
        "nh4": plant[f"{lane}_nh4"],
        "no3": plant[f"{lane}_no3"],
        "o2": plant[f"{lane}_o2"],
        "o2_set": plant[f"{lane}_o2_set"],
        "temp": plant[f"{lane}_temp"],
        "load": plant["inflow"] * plant["inflow_nh4"] / 1000 / 60,   # kg NH4-N in this minute
    }, index=plant.index)
    t["empty"] = t["nh4"].isna() | t["o2"].isna()                    # a minute with a hole in it
    t["cycle"] = cycle_numbers(t["phase"])

    every = t.groupby("cycle")                        # all minutes of each cycle
    on = t[t["phase"] == 1].groupby("cycle")          # only its air-on minutes
    off = t[t["phase"] == 2].groupby("cycle")         # only its air-off minutes

    c = pd.DataFrame({
        "start": every["time"].first(),
        "end": every["time"].last(),
        "length_min": every.size(),
        "on_min": on.size(),
        "off_min": off.size(),
        "air_m3": every["air"].sum(),
        "air_on_m3": on["air"].sum(),
        "temp": every["temp"].mean(),
        "load_kg": every["load"].sum(min_count=1),    # empty when there is no inflow data
        "nh4_start": on["nh4"].first(),               # when the air switches on
        "nh4_end_on": on["nh4"].last(),               # when the air switches off
        "nh4_max": every["nh4"].max(),
        "no3_end_on": on["no3"].last(),               # when the air switches off
        "no3_end": off["no3"].last(),                 # at the end of the air-off phase
        "o2_mean_on": on["o2"].mean(),
        "o2_set_on": on["o2_set"].mean(),
        "empty_min": every["empty"].sum(),
    })
    c = c[(c.index > 0) & (c.index < c.index.max())]  # drop the part before the first cycle and the unfinished last one
    c[["on_min", "off_min"]] = c[["on_min", "off_min"]].fillna(0)   # no off phase at all -> 0 minutes

    # Rates: how fast the bacteria work, in mg/L per hour
    on_hours = c["on_min"].where(c["on_min"] > 0) / 60       # .where: empty instead of dividing by 0
    off_hours = c["off_min"].where(c["off_min"] > 0) / 60
    c["nitrif_rate"] = (c["nh4_start"] - c["nh4_end_on"]) / on_hours     # NH4 falls while air is on
    c["denit_rate"] = (c["no3_end_on"] - c["no3_end"]) / off_hours       # NO3 falls while air is off
    c["air_in_on_pct"] = 100 * c["air_on_m3"] / c["air_m3"]

    # What kind of cycle, and can we trust it?
    c["kind"] = "normal"
    c.loc[c["length_min"] < SHORT_MIN, "kind"] = "short"
    c.loc[c["length_min"] > NONSTOP_MIN, "kind"] = "nonstop"
    c["ok"] = (c["kind"] == "normal") & (c["air_in_on_pct"] >= PHASE_OK_PCT) & (c["empty_min"] == 0)

    c.insert(0, "lane", lane)                         # first column: which lane
    return c.reset_index(drop=True)


def main():
    plant = pd.read_parquet(TABLE)
    cycles = pd.concat([cycles_for_lane(plant, lane) for lane in LANES], ignore_index=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cycles.to_parquet(OUT)
    print(f"Saved {OUT}: {len(cycles):,} cycles x {len(cycles.columns)} columns\n")

    print("Cycles per lane and kind:")
    print(cycles.groupby(["lane", "kind"]).size().unstack(fill_value=0).to_string(), "\n")
    mismatch = cycles["air_in_on_pct"] < PHASE_OK_PCT
    print(f"Cycles where the air does not match the phase: {mismatch.sum()}")
    print(f"Good cycles (ok = True): {cycles['ok'].sum():,} of {len(cycles):,}\n")

    good = cycles[cycles["ok"]]
    month = good["start"].dt.strftime("%Y-%m")
    columns = ["length_min", "on_min", "air_m3", "nitrif_rate", "denit_rate"]
    print("A typical (median) good cycle, per month, both lanes:")
    print(good.groupby(month)[columns].median().round(2).to_string())

    # The picture: three things per good cycle, over time
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    show = [("length_min", "Cycle length (min)"),
            ("air_m3", "Air per cycle (m³)"),
            ("nitrif_rate", "NH4 removal while air is on\n(mg/L per hour)")]
    for ax, (col, label) in zip(axes, show):
        for lane, color in [("bl1", "tab:blue"), ("bl2", "tab:orange")]:
            part = good[good["lane"] == lane]
            ax.scatter(part["start"], part[col], s=3, color=color, alpha=0.4, label=f"Lane {lane[-1]}")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", markerscale=4)
    fig.suptitle("Every good aeration cycle, August 2025 to September 2026")
    fig.tight_layout()

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "cycles.png"
    fig.savefig(out, dpi=120)
    print(f"\nSaved {out}")
    plt.show()


# Run main() only when you start this file yourself, NOT when a test imports it
if __name__ == "__main__":
    main()