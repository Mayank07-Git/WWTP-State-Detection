"""
KPIs with the REAL air flow (second data delivery). Needs outputs/merged_1min.csv.gz (run merge_data.py first).

Scenario A - ammonium (professor's example), Aug 2025 - Mar 2026 (needs inflow):
    air per removed ammonium  =  air volume [Nm3]  /  NH4-N removed [kg]
    NH4-N removed [kg] = inflow [m3/h] * (NH4 in - NH4 out) [mg/l = g/m3] / 1000 * hours
    lower = less air (energy) per kg of work done

Scenario B - over-aeration (our second scenario), all 14 months (no inflow needed):
    share of the air that was blown while the lane NH4 was already <= 0.3 mg/l
    (ammonium is already gone, so this air does almost nothing useful)
    plus: blower at limit = share of aerated minutes with air >= 2650 Nm3/h (lane maximum ~2700)

Assumptions to confirm with the professor: air unit Nm3/h, inflow unit m3/h, inflow ammonium is the
plant inflow to both lanes. Sensor-flagged minutes are not removed here yet (first look).
Run: python src/kpis_air.py   -> outputs/kpi_air_monthly.csv, outputs/kpi_air_daily.csv
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NH4_DONE = 0.3      # mg/l: ammonium treated as "already removed"
AIR_MAX = 2650      # Nm3/h: blower practically at its limit
CONT_SHARE = 0.9    # a lane-day with >= 90 % aerated minutes counts as "continuous aeration"


def load() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "outputs" / "merged_1min.csv.gz", index_col=0, parse_dates=True)
    for v in [c for c in m.columns if c.startswith("valve")]:
        m.loc[m[v] > 100, v] = np.nan                    # valve positions above 100 % are errors
    for ln in ("bl1", "bl2"):
        m.loc[m[f"{ln}_phase_soll"] == 0, f"{ln}_phase_soll"] = np.nan   # phase 0 = undefined
    return m


def daily(m: pd.DataFrame) -> pd.DataFrame:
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


def monthly(d: pd.DataFrame) -> pd.DataFrame:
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


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    d = daily(load())
    d.to_csv(OUT / "kpi_air_daily.csv")
    mo = monthly(d)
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
