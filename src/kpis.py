"""
STEP 2 - KPIs.

  Delivery 1 (no air flow yet): energy proxy = aerated lane-hours per kg NH4-N  -> daily_kpis()
  Delivery 2 (real air flow), all literature-based, see docs/PROJECT_NOTES.md:
    A  air per kg NH4-N removed [Nm3/kg]   (energy per kg N removed, Longo et al. 2016)   -> air_daily()
    B  share of air blown while NH4 <= 0.3 (over-aeration, ammonia-based control idea)
    C  TIN = NH4 + NO3 in the lane            (total nitrogen, BSM1 evaluation criterion)  -> extra_kpis()
    D-G O2 below setpoint, air per mg/L NH4 drop, throttling, lane balance

Flow unit is not confirmed (m3/h assumed). If it is L/s, loads x 3.6; ratios do not change.
Run:  python src/kpis.py
Out:  outputs/kpi_daily.csv, kpi_monthly.csv, kpi_air_daily.csv, kpi_air_monthly.csv,
      kpi_extra_monthly.csv, kpi_extra_cycles.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load, load_merged

# ================================================================ delivery 1: aeration-time KPIs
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


# ================================================================ delivery 2: KPIs A-C with real air flow
NH4_DONE = 0.3      # mg/l: ammonium treated as "already removed"
AIR_MAX = 2650      # Nm3/h: blower practically at its limit
CONT_SHARE = 0.9    # a lane-day with >= 90 % aerated minutes counts as "continuous aeration"





def air_daily(m: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for ln in ("bl1", "bl2"):
        air_m3 = m[f"{ln}_air"].clip(lower=0) / 60                     # Nm3 per minute
        aer = m[f"{ln}_phase_soll"] == 1
        done = m[f"{ln}_nh4nitri"] <= NH4_DONE
        g = pd.DataFrame({
            "air": air_m3,
            "air_done": air_m3.where(done),
            "aer_min": aer.astype(float).where(m[f"{ln}_phase_soll"].notna()),
            "sat_min": ((m[f"{ln}_air"] >= AIR_MAX) & aer).astype(float).where(aer),
            "nh4_out": m[f"{ln}_nh4nitri"],
        }).resample("D")
        rows[ln] = pd.DataFrame({
            f"{ln}_air_m3": g["air"].sum(min_count=1200),
            f"{ln}_overaer_share": g["air_done"].sum() / g["air"].sum(),
            f"{ln}_aerated_share": g["aer_min"].mean(),
            f"{ln}_blower_limit_share": g["sat_min"].mean(),
            f"{ln}_nh4_out": g["nh4_out"].mean(),
        })
    d = pd.concat(rows.values(), axis=1)
    for ln in ("bl1", "bl2"):
        d[f"{ln}_continuous"] = d[f"{ln}_aerated_share"] >= CONT_SHARE

    # scenario A: plant level (both lanes), only where inflow exists
    nh4_out = m[["bl1_nh4nitri", "bl2_nh4nitri"]].mean(axis=1)
    removed_kg = (m["zulauf_menge"] * (m["zulauf_nh4"] - nh4_out).clip(lower=0) / 1000 / 60)
    d["nh4_removed_kg"] = removed_kg.resample("D").sum(min_count=1200)
    d["air_total_m3"] = d["bl1_air_m3"] + d["bl2_air_m3"]
    d["air_per_kg_nh4"] = d["air_total_m3"] / d["nh4_removed_kg"]
    d["temp"] = m[["bl1_temp", "bl2_temp"]].mean(axis=1).resample("D").mean()
    d["any_continuous"] = d["bl1_continuous"] | d["bl2_continuous"]
    return d


def air_monthly(d: pd.DataFrame) -> pd.DataFrame:
    g = d.resample("MS")
    out = pd.DataFrame({
        "temp": g["temp"].mean().round(1),
        "air_total_1000m3": (g["air_total_m3"].sum() / 1000).round(0),
        "nh4_removed_kg": g["nh4_removed_kg"].sum(min_count=1).round(0),
        "air_per_kg_nh4": (g["air_total_m3"].sum() / g["nh4_removed_kg"].sum(min_count=1)).round(0),
        "overaer_share_bl1": g["bl1_overaer_share"].mean().round(3),
        "overaer_share_bl2": g["bl2_overaer_share"].mean().round(3),
        "blower_limit_bl1": g["bl1_blower_limit_share"].mean().round(3),
        "blower_limit_bl2": g["bl2_blower_limit_share"].mean().round(3),
        "continuous_lane_days": (g["bl1_continuous"].sum() + g["bl2_continuous"].sum()),
        "nh4_out_mean": ((g["bl1_nh4_out"].mean() + g["bl2_nh4_out"].mean()) / 2).round(2),
    })
    out.index = out.index.strftime("%Y-%m")
    return out


# ================================================================ delivery 2: extra KPIs D-G
VALVES = {"bl1": ["valve_1v01", "valve_1v02"], "bl2": ["valve_1v03", "valve_1v04"]}


def air_cycles(m: pd.DataFrame, ln: str) -> pd.DataFrame:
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


def extra_kpis():
    m = load_merged()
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
        cyc.append(air_cycles(m, ln))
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


def old_kpis():
    clean, _ = load(ROOT / "data" / "raw.csv")
    k = daily_kpis(clean)
    k.round(3).to_csv(OUT / "kpi_daily.csv")
    km = k.copy(); km.index = pd.to_datetime(km.index)
    monthly = km.resample("MS").mean(numeric_only=True)
    monthly.round(2).to_csv(OUT / "kpi_monthly.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(monthly[["temp_C", "inflow_m3_d", "load_in_kgN_d", "removal_%", "nh4_out_mean", "no3_out_mean",
                   "aer_share_%", "aer_h_per_kgN", "over_aer_%"]].round(2))


def air_kpis():
    d = air_daily(load_merged())
    d.to_csv(OUT / "kpi_air_daily.csv")
    mo = air_monthly(d)
    mo.to_csv(OUT / "kpi_air_monthly.csv")
    pd.set_option("display.width", 200)
    print(mo.to_string())
    a = d.dropna(subset=["air_per_kg_nh4"])
    a = a[np.isfinite(a["air_per_kg_nh4"])]
    print("\nScenario A, median air per kg NH4-N removed (Aug-Mar):")
    print(a.groupby("any_continuous")["air_per_kg_nh4"].describe()[["count", "25%", "50%", "75%"]].round(0))
    print("\nScenario B, over-aeration share, continuous vs intermittent lane-days (all months):")
    for ln in ("bl1", "bl2"):
        print(ln, d.groupby(f"{ln}_continuous")[f"{ln}_overaer_share"].median().round(3).to_dict())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    old_kpis()
    if (OUT / "merged_1min.csv.gz").exists():
        air_kpis()
        extra_kpis()
    else:
        print("outputs/merged_1min.csv.gz not found -> air-flow KPIs skipped (run data.py with delivery 2)")
