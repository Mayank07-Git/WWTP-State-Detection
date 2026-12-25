"""
Step 1 of the high-load detection: LOOK at the real data.

Plots one period of the plant data in 4 panels:
  1. inflow (Zulauf)            2. ammonium in the inflow
  3. ammonium LOAD = flow x concentration (what the bacteria must remove)
  4. ammonium in the two aeration lanes (what the tank sensors see)

Usage (from the repo folder):
  python src/highload/plot_week.py --top            # list the 10 strongest flow rises (likely rain) -> good weeks to look at
  python src/highload/plot_week.py 2026-01-14       # plot 7 days starting at that date
  python src/highload/plot_week.py 2026-01-14 3     # plot 3 days

Input : data/raw.csv  (old combined file, the only one with inflow: Aug 2025 - Mar 2026)
Output: outputs/highload/week_<date>.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw.csv"
OUT = ROOT / "outputs" / "highload"

# Unit of the inflow column 'zulauf_menge'. NOT yet confirmed by Prof. Kern.
# Whiteboard said l/s. If it turns out to be m3/h, change FLOW_UNIT to "m3/h".
FLOW_UNIT = "l/s"
TO_KG_PER_DAY = {"l/s": 86400 / 1e6, "m3/h": 24 / 1000}[FLOW_UNIT]   # Q * C * this = kg/d


def load():
    df = pd.read_csv(DATA, parse_dates=["timestamp"], index_col="timestamp")
    df = df[~df.index.duplicated()].sort_index()
    df["load_kgd"] = df["zulauf_menge"] * df["zulauf_nh4"] * TO_KG_PER_DAY
    return df


def top_rises(df, n=10):
    """Days with the largest 1-hour rise in inflow -> candidates for rain events."""
    q = df["zulauf_menge"].resample("10min").mean()
    rise = (q - q.shift(6)).resample("D").max()          # biggest rise within 60 min, per day
    peak_load = df["load_kgd"].resample("D").max()
    t = pd.DataFrame({"max 1h flow rise": rise, "max NH4 load [kg/d]": peak_load}).dropna()
    return t.sort_values("max 1h flow rise", ascending=False).head(n).round(0)


def plot(df, start, days):
    t0 = pd.Timestamp(start, tz="UTC")
    w = df.loc[t0: t0 + pd.Timedelta(days=days)]
    if w.empty:
        sys.exit(f"No data for {start}. Inflow data covers {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}.")
    dry95 = df["load_kgd"].quantile(0.95)                # simple first threshold (refined in labels.py)

    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(w.index, w["zulauf_menge"], color="#3A86FF", lw=0.8)
    ax[0].set_ylabel(f"Zulauf\n[{FLOW_UNIT}]")
    ax[1].plot(w.index, w["zulauf_nh4"], color="#D1495B", lw=0.8)
    ax[1].set_ylabel("NH4 inflow\n[mg/l]")
    ax[2].plot(w.index, w["load_kgd"], color="#0F4C5C", lw=0.8)
    ax[2].axhline(dry95, color="grey", ls=":", lw=1)
    ax[2].text(w.index[0], dry95, " 95th percentile of all data (first rough threshold)", va="bottom", fontsize=8, color="grey")
    ax[2].fill_between(w.index, 0, w["load_kgd"].max() * 1.05, where=w["load_kgd"] > dry95,
                       color="#E36414", alpha=0.15, lw=0, label="load above threshold")
    ax[2].set_ylabel("NH4 load\n[kg/d]")
    ax[2].legend(loc="upper left", fontsize=8)
    ax[3].plot(w.index, w["bl1_nh4nitri"], lw=0.8, label="lane 1 (BL1)")
    ax[3].plot(w.index, w["bl2_nh4nitri"], lw=0.8, label="lane 2 (BL2)")
    ax[3].set_ylabel("NH4 in tank\n[mg/l]")
    ax[3].legend(loc="upper left", fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"Real plant data {start} (+{days} days) - inflow vs. tank ammonium")
    fig.tight_layout()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"week_{start}.png"
    fig.savefig(path, dpi=130)
    print("Saved", path)


if __name__ == "__main__":
    df = load()
    if len(sys.argv) < 2:
        print(__doc__)
    elif sys.argv[1] == "--top":
        print("Days with the strongest inflow rise (likely rain). Plot one with: python src/highload/plot_week.py <date>\n")
        print(top_rises(df).to_string())
    else:
        plot(df, sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 7)
