"""Figures for the air-flow KPIs. Run after kpis_air.py -> outputs/fig_air_kpis.png"""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
mo = pd.read_csv(ROOT / "outputs" / "kpi_air_monthly.csv", index_col=0)
d = pd.read_csv(ROOT / "outputs" / "kpi_air_daily.csv", index_col=0, parse_dates=True)
(ROOT / "outputs").mkdir(exist_ok=True)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
a = mo["air_per_kg_nh4"].dropna()
ax[0].bar(a.index, a.values, color="#2b6cb0")
ax[0].set_title("A  Air per kg NH4-N removed (needs inflow)")
ax[0].set_ylabel("Nm³ air / kg NH4-N"); ax[0].tick_params(axis="x", rotation=60)

ov = (mo["overaer_share_bl1"] + mo["overaer_share_bl2"]) / 2 * 100
ax[1].bar(ov.index, ov.values, color="#c05621")
ax[1].set_title("B  Air blown while NH4 ≤ 0.3 mg/l (%)")
ax[1].set_ylabel("% of air volume"); ax[1].tick_params(axis="x", rotation=60)
ax[1].annotate("June: NH4 sensor never < 0.4\n(offset? ask professor)", xy=(10, 1), xytext=(6.5, 38),
               arrowprops=dict(arrowstyle="->"), fontsize=8)

s = d["2026-01":"2026-03"]; s = s[np.isfinite(s["air_per_kg_nh4"])]
grp = s.groupby("any_continuous")
vals = [grp.get_group(False)["air_per_kg_nh4"], grp.get_group(True)["air_per_kg_nh4"]]
ax[2].boxplot(vals, tick_labels=[f"intermittent\n(n={len(vals[0])})", f"continuous\n(n={len(vals[1])})"])
ax[2].set_title("Jan–Mar 2026, same temp. & load")
ax[2].set_ylabel("Nm³ air / kg NH4-N")
for i, v in enumerate(vals, 1):
    ax[2].text(i, v.median(), f" {v.median():.0f}", va="bottom", fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "outputs" / "fig_air_kpis.png", dpi=150)
print("written outputs/fig_air_kpis.png")

# ---- second figure: extra KPIs (run kpis_extra.py first) ----
ex = ROOT / "outputs" / "kpi_extra_monthly.csv"
if ex.exists():
    e = pd.read_csv(ex, index_col=0)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].bar(e.index, e["air_per_mgl_nh4"], color="#2f855a")
    ax[0].set_title("E  Air per mg/l NH4 drop, per aeration phase")
    ax[0].set_ylabel("Nm³ per mg/l"); ax[0].tick_params(axis="x", rotation=60)
    o2 = (e["o2_not_reached_bl1"] + e["o2_not_reached_bl2"]) / 2 * 100
    ax[1].bar(e.index, o2, color="#6b46c1")
    ax[1].set_title("D  O2 > 0.5 mg/l below setpoint (% aerated min.)")
    ax[1].set_ylabel("%"); ax[1].tick_params(axis="x", rotation=60)
    ax[2].plot(e.index, e["tin_out"], "o-", label="TIN = NH4 + NO3")
    ax[2].plot(e.index, e["no3_out"], "s--", label="NO3")
    ax[2].set_title("C  Nitrogen in the lane (mg/l)")
    ax[2].legend(); ax[2].tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / "fig_extra_kpis.png", dpi=150)
    print("written outputs/fig_extra_kpis.png")
