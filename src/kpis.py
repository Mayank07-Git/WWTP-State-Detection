"""
Daily KPIs for the Klärwerk dataset.

IMPORTANT: the dataset has NO blower power (kWh) and NO air flow.
So the professor's KPI "NH4 per kWh" cannot be computed yet.
Until energy data arrives we use AERATION TIME as the energy proxy:
blowers run (roughly) only in phase 1, so aerated minutes ~ blower running time.
When kWh data arrives, replace `aer_h` by kWh and the same code gives the real KPI.

Flow unit is not yet confirmed. All loads assume m3/h.
If the flow is in L/s, multiply every load (kg/d) by 3.6.
Ratios between days/states are NOT affected by this factor.

Run:  python src/kpis.py   ->  outputs/kpi_daily.csv, outputs/kpi_monthly.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from load_data import load

ROOT = Path(__file__).resolve().parents[1]
FLOW_TO_M3H = 1.0          # change to 3.6 if zulauf_menge is in L/s
LOW_NH4 = 0.3              # mg/L: below this there is little ammonium left to nitrify


def daily_kpis(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    q = x["zulauf_menge"] * FLOW_TO_M3H                       # m3/h
    nh4_out = x[["bl1_nh4nitri", "bl2_nh4nitri"]].mean(axis=1)
    no3_out = x[["bl1_no3nitri", "bl2_no3nitri"]].mean(axis=1)
    # kg N per minute = m3/h / 60 * mg/L / 1000
    x["load_in"] = q / 60 * x["zulauf_nh4"] / 1000
    x["nh4_removed"] = q / 60 * (x["zulauf_nh4"] - nh4_out) / 1000
    x["aer1"] = (x["bl1_phase_soll"] == 1).astype(float)
    x["aer2"] = (x["bl2_phase_soll"] == 1).astype(float)
    # aeration while almost no ammonium is left = likely over-aeration
    x["over1"] = x["aer1"] * (x["bl1_nh4nitri"] <= LOW_NH4)
    x["over2"] = x["aer2"] * (x["bl2_nh4nitri"] <= LOW_NH4)
    x["nh4_out"], x["no3_out"] = nh4_out, no3_out
    x["tin_out"] = nh4_out + no3_out
    x["do_err1"] = (x["bl1_o2"] - x["bl1_o2_soll"]).abs().where(x["aer1"] == 1)
    x["temp"] = x[["bl1_temp", "bl2_temp"]].mean(axis=1)

    g = x.resample("D")
    k = pd.DataFrame({
        "coverage_%": 100 * g["nh4_removed"].count() / 1440,
        "temp_C": g["temp"].mean(),
        "inflow_m3_d": g["zulauf_menge"].mean() * FLOW_TO_M3H * 24,
        "nh4_in_mg_L": g["zulauf_nh4"].mean(),
        "load_in_kgN_d": g["load_in"].sum(min_count=1200),
        "nh4_removed_kgN_d": g["nh4_removed"].sum(min_count=1200),
        "nh4_out_mean": g["nh4_out"].mean(),
        "nh4_out_p95": g["nh4_out"].quantile(0.95),
        "no3_out_mean": g["no3_out"].mean(),
        "tin_out_mean": g["tin_out"].mean(),
        "aer_share_%": 100 * (g["aer1"].mean() + g["aer2"].mean()) / 2,
        "aer_h": (g["aer1"].sum() + g["aer2"].sum()) / 60,     # lane-hours aerated per day
        "over_aer_h": (g["over1"].sum() + g["over2"].sum()) / 60,
        "do_sp_mean": g["bl1_o2_soll"].mean(),
        "do_abs_err": g["do_err1"].mean(),
    })
    # efficiency KPIs (energy proxy = aerated lane-hours)
    k["kgN_per_aer_h"] = k["nh4_removed_kgN_d"] / k["aer_h"]          # higher = better
    k["aer_h_per_kgN"] = k["aer_h"] / k["nh4_removed_kgN_d"]          # lower = better (-> kWh/kgN later)
    k["over_aer_%"] = 100 * k["over_aer_h"] / k["aer_h"]
    k["removal_%"] = 100 * k["nh4_removed_kgN_d"] / k["load_in_kgN_d"]
    k["cont_aeration_day"] = k["aer_share_%"] > 95
    k.index = k.index.date
    k.index.name = "date"
    return k


if __name__ == "__main__":
    clean, _ = load(ROOT / "data" / "raw.csv")
    k = daily_kpis(clean)
    k.round(3).to_csv(ROOT / "outputs" / "kpi_daily.csv")
    km = k.copy(); km.index = pd.to_datetime(km.index)
    monthly = km.resample("MS").mean(numeric_only=True)
    monthly.round(2).to_csv(ROOT / "outputs" / "kpi_monthly.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(monthly[["temp_C", "inflow_m3_d", "load_in_kgN_d", "removal_%", "nh4_out_mean", "no3_out_mean",
                   "aer_share_%", "aer_h_per_kgN", "over_aer_%"]].round(2))
