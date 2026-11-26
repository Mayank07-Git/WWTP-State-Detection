"""
Extra KPIs (all 14 months, none of them needs inflow). Needs outputs/merged_1min.csv.gz.

C  Nitrogen trade-off   TIN out = NH4 + NO3 in the lane [mg/l]. Continuous aeration lowers NH4 but stops
                        denitrification, so NO3 goes up. Is the total nitrogen better or worse?
D  DO control quality   in aeration phases: share of minutes where O2 is more than 0.5 mg/l BELOW its setpoint
                        (the controller asks for oxygen the blowers cannot deliver)
E  Air per cycle        per intermittent aeration phase: air [Nm3] / NH4 drop in the lane [mg/l]
                        = how much air one mg/l of ammonium costs (lower = better)
F  Throttling          share of aerated minutes with blower at limit (>= 2650 Nm3/h) but the lane valves NOT at
                        their upper stop (valves never exceed ~44 % / ~28 %, so "upper stop" = within 2 points of
                        each valve's 99th percentile). Blower flat out while valves throttle = wasted energy.
G  Lane balance         air of lane 2 / air of lane 1

Run: python src/kpis_extra.py -> outputs/kpi_extra_monthly.csv, outputs/kpi_extra_cycles.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from kpis_air import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
VALVES = {"bl1": ["valve_1v01", "valve_1v02"], "bl2": ["valve_1v03", "valve_1v04"]}


def cycles(m: pd.DataFrame, ln: str) -> pd.DataFrame:
    """one row per aeration phase (phase == 1 block), intermittent-sized only (20-120 min)"""
    ph = m[f"{ln}_phase_soll"]
    block = (ph != ph.shift()).cumsum()
    g = pd.DataFrame({"ph": ph, "b": block, "air": m[f"{ln}_air"].clip(lower=0) / 60,
                      "nh4": m[f"{ln}_nh4nitri"]})
    g = g[g.ph == 1]
    c = g.groupby("b").agg(start=("air", lambda s: s.index[0]), minutes=("air", "size"),
                           air_m3=("air", "sum"), nh4_start=("nh4", "first"), nh4_end=("nh4", "last"))
    c = c[(c.minutes >= 20) & (c.minutes <= 120)].copy()
    c["nh4_drop"] = c.nh4_start - c.nh4_end
    c = c[c.nh4_drop >= 0.3]                                  # ignore phases with (almost) no measurable drop
    c["air_per_mgl"] = c.air_m3 / c.nh4_drop
    c["lane"] = ln
    return c.set_index("start")


def main():
    m = load()
    daily = pd.read_csv(OUT / "kpi_air_daily.csv", index_col=0, parse_dates=True)
    rows, cyc = {}, []
    for ln in ("bl1", "bl2"):
        aer = m[f"{ln}_phase_soll"] == 1
        tin = m[f"{ln}_nh4nitri"] + m[f"{ln}_no3nitri"]
        below = (m[f"{ln}_o2"] < m[f"{ln}_o2_soll"] - 0.5).astype(float).where(aer)
        top = pd.concat([m[v] >= m[v].quantile(0.99) - 2 for v in VALVES[ln]], axis=1).all(axis=1)
        sat = m[f"{ln}_air"] >= 2650
        vopen = (sat & ~top).astype(float).where(aer & m[VALVES[ln]].notna().all(axis=1))
        d = pd.DataFrame({"tin": tin, "no3": m[f"{ln}_no3nitri"], "below": below, "vopen": vopen}).resample("D").mean()
        d["continuous"] = daily[f"{ln}_continuous"].reindex(d.index)
        rows[ln] = d
        cyc.append(cycles(m, ln))
    cyc = pd.concat(cyc)
    cyc.to_csv(OUT / "kpi_extra_cycles.csv")

    mo = pd.DataFrame({
        "tin_out": ((rows["bl1"].tin + rows["bl2"].tin) / 2).resample("MS").mean().round(2),
        "no3_out": ((rows["bl1"].no3 + rows["bl2"].no3) / 2).resample("MS").mean().round(2),
        "o2_not_reached_bl1": rows["bl1"].below.resample("MS").mean().round(3),
        "o2_not_reached_bl2": rows["bl2"].below.resample("MS").mean().round(3),
        "air_per_mgl_nh4": cyc.air_per_mgl.resample("MS").median().round(0),
        "throttled_bl1": rows["bl1"].vopen.resample("MS").mean().round(3),
        "throttled_bl2": rows["bl2"].vopen.resample("MS").mean().round(3),
        "air_ratio_bl2_bl1": (daily.bl2_air_m3.resample("MS").sum() / daily.bl1_air_m3.resample("MS").sum()).round(2),
    })
    mo.index = mo.index.strftime("%Y-%m")
    mo.to_csv(OUT / "kpi_extra_monthly.csv")
    pd.set_option("display.width", 220)
    print(mo.to_string())

    print("\nC  continuous vs intermittent lane-days (median):")
    both = pd.concat([rows["bl1"], rows["bl2"]]).dropna(subset=["continuous"])
    print(both.groupby("continuous")[["tin", "no3", "below"]].median().round(2))
    jm = pd.concat([rows["bl1"]["2026-01":"2026-03"], rows["bl2"]["2026-01":"2026-03"]]).dropna(subset=["continuous"])
    print("   Jan-Mar only:"); print(jm.groupby("continuous")[["tin", "no3"]].median().round(2))
    print(f"\nE  cycles used: {len(cyc)}, median air per mg/l NH4 drop: {cyc.air_per_mgl.median():.0f} Nm3")
    print(cyc.groupby("lane").air_per_mgl.median().round(0).to_dict())


if __name__ == "__main__":
    main()
