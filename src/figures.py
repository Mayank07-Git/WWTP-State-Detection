"""
FIGURES for the report and slides.
  plant_figures(): delivery 1 overview, a normal day, the switch into continuous aeration, setpoint vs NH4,
                   energy proxy, daily profile                                  -> fig1 .. fig6
  air_figures():   KPIs A-G with real air flow (delivery 2)                      -> fig_air_kpis, fig_extra_kpis
(SOM figures fig7-fig10 are made by states.py, PCA/t-SNE figures by pca_tsne.py.)
Run:  python src/figures.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load, phase_episodes
from kpis import daily_kpis

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 120})
C_AER, C_DENI, C_ACC, C_GREY = "#2a6fdb", "#e07b39", "#c03a2b", "#777777"


def plant_figures():
    clean, flags = load(ROOT / "data" / "raw.csv")
    k = daily_kpis(clean)
    k.index = pd.to_datetime(k.index).tz_localize("UTC")
    cont_days = k.index[k["cont_aeration_day"]]


    def shade_cont(ax):
        for d in cont_days:
            ax.axvspan(d, d + pd.Timedelta("1D"), color=C_ACC, alpha=0.10, lw=0)


    # 1 ---------------------------------------------------------------- overview
    daily = clean.resample("D").mean()
    fig, ax = plt.subplots(6, 1, figsize=(11, 11), sharex=True)
    ax[0].plot(daily.index, daily.bl1_temp, label="lane 1"); ax[0].plot(daily.index, daily.bl2_temp, label="lane 2")
    ax[0].set_ylabel("Temp [°C]"); ax[0].legend(loc="upper right", frameon=False)
    ax[1].plot(k.index, k.inflow_m3_d / 1000, color=C_GREY); ax[1].set_ylabel("Inflow\n[1000 m³/d]*")
    ax[2].plot(k.index, k.load_in_kgN_d, color=C_GREY); ax[2].set_ylabel("NH₄-N load in\n[kg/d]*")
    ax[3].plot(daily.index, daily.bl1_nh4nitri, label="lane 1"); ax[3].plot(daily.index, daily.bl2_nh4nitri, label="lane 2")
    ax[3].set_ylabel("NH₄-N tank\n[mg/L]")
    ax[4].plot(daily.index, daily.bl1_no3nitri, label="lane 1"); ax[4].plot(daily.index, daily.bl2_no3nitri, label="lane 2")
    ax[4].set_ylabel("NO₃-N tank\n[mg/L]")
    ax[5].plot(k.index, k["aer_share_%"], color=C_AER); ax[5].set_ylabel("Aerated time\n[% of day]")
    ax[5].axhline(100, color=C_ACC, lw=0.8, ls="--")
    for a in ax: shade_cont(a)
    ax[0].set_title("Daily means, Aug 2025 – Mar 2026. Red bands = days with continuous aeration (>95 % aerated)", loc="left")
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.text(0.01, 0.005, "* assumes inflow in m³/h; multiply by 3.6 if the unit is L/s", fontsize=8, color=C_GREY)
    fig.tight_layout(); fig.savefig(OUT / "fig1_overview.png"); plt.close(fig)


    # 2 ---------------------------------------------------------------- one normal day, lane 1
    def zoom(a, b, title, fname):
        x = clean.loc[a:b]
        fig, ax = plt.subplots(4, 1, figsize=(11, 7.5), sharex=True)
        ep = phase_episodes(x.bl1_phase_soll)
        for axx in ax:
            for _, e in ep[ep.phase == 1].iterrows():
                axx.axvspan(e.start, e.end + pd.Timedelta("1min"), color=C_AER, alpha=0.12, lw=0)
        ax[0].plot(x.index, x.bl1_o2, color=C_AER, label="DO measured")
        ax[0].plot(x.index, x.bl1_o2_soll, color="k", lw=0.8, ls="--", label="DO setpoint")
        ax[0].set_ylabel("O₂ [mg/L]"); ax[0].legend(loc="upper right", frameon=False, ncol=2)
        ax[1].plot(x.index, x.bl1_nh4nitri, color=C_DENI); ax[1].set_ylabel("NH₄-N [mg/L]")
        ax[2].plot(x.index, x.bl1_no3nitri, color="#3a9a5b"); ax[2].set_ylabel("NO₃-N [mg/L]")
        ax[3].plot(x.index, x.zulauf_menge, color=C_GREY); ax[3].set_ylabel("Inflow*")
        ax[0].set_title(title + "   (blue background = phase 1, aerated)", loc="left")
        ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
        fig.tight_layout(); fig.savefig(OUT / fname); plt.close(fig)


    zoom("2025-11-12 00:00", "2025-11-12 23:59", "Lane 1, a normal day (12 Nov 2025): intermittent aeration", "fig2_normal_day.png")
    zoom("2026-01-14 12:00", "2026-01-17 12:00", "Lane 1, switch into continuous aeration (15 Jan 2026)", "fig3_continuous_switch.png")

    # 4 ---------------------------------------------------------------- DO setpoint vs NH4
    x = clean[clean.bl1_phase_soll == 1]
    bins = [0, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 8]
    g = x.groupby(pd.cut(x.bl1_nh4nitri, bins), observed=True)["bl1_o2_soll"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.errorbar(range(len(g.mean())), g.mean(), yerr=g.std(), fmt="o-", color=C_AER, capsize=3)
    ax.set_xticks(range(len(g.mean()))); ax.set_xticklabels([str(i) for i in g.mean().index], rotation=0, fontsize=8)
    ax.set_xlabel("Lane 1 NH₄-N [mg/L]"); ax.set_ylabel("DO setpoint [mg/L]")
    ax.set_title("DO setpoint rises with ammonium above ~1.5 mg/L (mean ± SD, aerated phases)", loc="left")
    fig.tight_layout(); fig.savefig(OUT / "fig4_setpoint_vs_nh4.png"); plt.close(fig)

    # 5 ---------------------------------------------------------------- efficiency KPI over time
    fig, ax = plt.subplots(figsize=(11, 3.8))
    m = k["cont_aeration_day"]
    ax.scatter(k.index[~m], k.aer_h_per_kgN[~m], s=12, color=C_AER, label="intermittent aeration days")
    ax.scatter(k.index[m], k.aer_h_per_kgN[m], s=16, color=C_ACC, label="continuous aeration days")
    ax.set_ylabel("Aerated lane-hours\nper kg NH₄-N removed*")
    ax.set_title("Energy proxy: continuous-aeration days need ~70 % more aeration time per kg NH₄-N (lower = better)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.tight_layout(); fig.savefig(OUT / "fig5_kpi_efficiency.png"); plt.close(fig)

    # 6 ---------------------------------------------------------------- diurnal profile
    loc = clean.copy(); loc.index = loc.index.tz_convert("Europe/Berlin")
    h = loc.groupby(loc.index.hour)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].plot(h.zulauf_menge.mean(), color=C_GREY); ax[0].set_title("Inflow*", loc="left")
    ax[1].plot(h.zulauf_nh4.mean(), color=C_DENI); ax[1].set_title("NH₄-N inflow [mg/L]", loc="left")
    ax[2].plot(100 * h.bl1_phase_soll.apply(lambda s: (s == 1).mean()), color=C_AER); ax[2].set_title("Lane 1 aerated [% of time]", loc="left")
    for a in ax: a.set_xlabel("Hour of day (local time)")
    fig.tight_layout(); fig.savefig(OUT / "fig6_daily_profile.png"); plt.close(fig)
    print("figures written")


def air_figures():
    if not (OUT / "kpi_air_monthly.csv").exists():
        print("air-flow KPI files not found -> air figures skipped")
        return
    mo = pd.read_csv(OUT / "kpi_air_monthly.csv", index_col=0)
    d = pd.read_csv(ROOT / "outputs" / "kpi_air_daily.csv", index_col=0, parse_dates=True)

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


if __name__ == "__main__":
    plant_figures()
    air_figures()
