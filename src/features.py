"""
STEP 2+3: cycle table and daily feature table.

Cycle table (one row per aeration phase per lane):
  - air-on phase  -> net NITRIFICATION rate = how fast NH4 falls  [mg/L per hour]
  - air-off phase -> net DENITRIFICATION rate = how fast NO3 falls [mg/L per hour]
  "net" = removal minus what new inflow brings in. Single cycles are noisy, so we use daily medians.

Daily feature table, two groups:
  A = PLANT CONDITION  (goes into the SOM)      -> what the plant faces + how the biology behaves
  B = OPERATION/RESULT (NOT in the SOM)         -> what the control did and what it cost (KPIs)

The same function `window_features()` works on ONE day of history (offline) and on the
LAST 24 HOURS of live data (online, OPC UA client). That is why it takes any time window.

Run:  python src/features.py  -> outputs/cycles.csv, outputs/features_daily.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from load_data import load, phase_episodes

ROOT = Path(__file__).resolve().parents[1]
FLOW_TO_M3H = 1.0       # 3.6 if inflow is in L/s
LOW_NH4 = 0.3

FEATURES_A = ["temp", "inflow", "nh4_in", "load_in", "peak_ratio", "nit_rate", "deni_rate"]
FEATURES_B = ["aer_share", "continuous", "do_sp", "do_plateau", "nh4_out", "nh4_out_p95",
              "no3_out", "tin_out", "aer_h_per_kgN", "over_aer"]


# ------------------------------------------------------------------ cycles
def slope_per_hour(s: pd.Series) -> float:
    s = s.dropna()
    if len(s) < 15:
        return np.nan
    t = (s.index - s.index[0]).total_seconds() / 3600
    return float(np.polyfit(t, s.values, 1)[0])


def cycle_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lane in ["bl1", "bl2"]:
        ep = phase_episodes(df[f"{lane}_phase_soll"])
        ep = ep[(ep.minutes >= 20) & (ep.minutes <= 180)]          # skip continuous runs
        for e in ep.itertuples():
            x = df.loc[e.start:e.end]
            nh4, no3 = x[f"{lane}_nh4nitri"], x[f"{lane}_no3nitri"]
            row = {"lane": lane, "start": e.start, "phase": int(e.phase), "minutes": e.minutes,
                   "nh4_start": nh4.iloc[:5].mean(), "no3_start": no3.iloc[:5].mean(),
                   "do_max": x[f"{lane}_o2"].max(), "do_sp": x[f"{lane}_o2_soll"].mean()}
            if e.phase == 1 and row["nh4_start"] >= 0.4:              # enough NH4 to see it fall
                row["nit_rate"] = -slope_per_hour(nh4)
            if e.phase == 2 and row["no3_start"] >= 1.0:              # enough NO3 to see it fall
                row["deni_rate"] = -slope_per_hour(no3)
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ one window -> one feature row
def window_features(x: pd.DataFrame, cycles: pd.DataFrame | None = None) -> dict:
    """Features for ONE time window (a calendar day offline, or the last 24 h online)."""
    q = x["zulauf_menge"] * FLOW_TO_M3H
    nh4_out = x[["bl1_nh4nitri", "bl2_nh4nitri"]].mean(axis=1)
    no3_out = x[["bl1_no3nitri", "bl2_no3nitri"]].mean(axis=1)
    aer = pd.concat([x["bl1_phase_soll"] == 1, x["bl2_phase_soll"] == 1], axis=1)
    hours = len(x) / 60
    load_in = (q / 60 * x["zulauf_nh4"] / 1000).sum() * 24 / hours          # kg N per day
    removed = (q / 60 * (x["zulauf_nh4"] - nh4_out) / 1000).sum() * 24 / hours
    aer_h = aer.sum().sum() / 60 * 24 / hours                                 # lane-hours per day

    f = {
        # A: plant condition
        "temp": x[["bl1_temp", "bl2_temp"]].mean(axis=1).mean(),
        "inflow": q.mean(),
        "nh4_in": x["zulauf_nh4"].mean(),
        "load_in": load_in,
        "peak_ratio": q.quantile(0.95) / q.median() if q.median() > 0 else np.nan,  # rain/storm sign
        "nit_rate": np.nan, "deni_rate": np.nan,
        # B: operation and result
        "aer_share": 100 * aer.mean().mean(),
        "continuous": float(aer.mean().mean() > 0.95),
        "do_sp": x["bl1_o2_soll"].where(x["bl1_phase_soll"] == 1).mean(),
        "do_plateau": np.nan,
        "nh4_out": nh4_out.mean(),
        "nh4_out_p95": nh4_out.quantile(0.95),
        "no3_out": no3_out.mean(),
        "tin_out": (nh4_out + no3_out).mean(),
        "aer_h_per_kgN": aer_h / removed if removed > 0 else np.nan,
        "over_aer": 100 * ((aer.iloc[:, 0] & (x["bl1_nh4nitri"] <= LOW_NH4)).sum()
                           + (aer.iloc[:, 1] & (x["bl2_nh4nitri"] <= LOW_NH4)).sum())
                    / max(aer.sum().sum(), 1),
        "aer_h": aer_h, "removed_kgN": removed,
    }
    if cycles is not None and len(cycles):
        # columns can be missing when no cycle qualified (e.g. continuous aeration)
        f["nit_rate"] = cycles["nit_rate"].median() if "nit_rate" in cycles else np.nan
        f["deni_rate"] = cycles["deni_rate"].median() if "deni_rate" in cycles else np.nan
        on = cycles[cycles.phase == 1]
        if len(on):
            f["do_plateau"] = 100 * (on["do_max"] < on["do_sp"] - 0.5).mean()
    return f


def daily_features(df: pd.DataFrame, cyc: pd.DataFrame) -> pd.DataFrame:
    cyc = cyc.copy()
    cyc["day"] = cyc["start"].dt.floor("D")
    rows = {}
    for day, x in df.groupby(df.index.floor("D")):
        if x["zulauf_menge"].notna().mean() < 0.8:          # skip days with < 80 % data
            continue
        rows[day] = window_features(x, cyc[cyc["day"] == day])
    feat = pd.DataFrame.from_dict(rows, orient="index")
    feat.index.name = "date"
    # rates do not exist on continuous-aeration days (no cycles): fill from neighbouring days,
    # because the biology changes slowly. Mark which values were filled.
    for c in ["nit_rate", "deni_rate"]:
        feat[c + "_filled"] = feat[c].isna()
        feat[c] = feat[c].interpolate(limit_direction="both")
    return feat


if __name__ == "__main__":
    clean, _ = load(ROOT / "data" / "raw.csv")
    cyc = cycle_table(clean)
    cyc.to_csv(ROOT / "outputs" / "cycles.csv", index=False)
    feat = daily_features(clean, cyc)
    feat.round(4).to_csv(ROOT / "outputs" / "features_daily.csv")
    pd.set_option("display.width", 220)
    print(f"cycles: {len(cyc)}   days: {len(feat)}   rates filled on {feat.nit_rate_filled.sum()} days")
    print(feat[FEATURES_A].describe().round(2))
    print(feat[FEATURES_A].corr().round(2))
