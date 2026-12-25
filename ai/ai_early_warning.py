"""
ai_early_warning.py      AI part 1: LOOK AHEAD

Question: can we see an ammonium peak coming BEFORE it is in the tank?

A neural network gets the last two hours of signals and answers one question every 10 minutes:
"Will tank NH4 go above 2 mg/L within the next 2 hours?"  The inputs are the ones from the
professor's whiteboard: inflow now, 10 min ago, 20 min ago, ... and how fast the inflow changes.

It is tested like in real life. For each month from November to March it learns only from the
months BEFORE, and is then judged on a month it has never seen. Five methods compete:

  1. Tank alarm         "warn me when tank NH4 itself gets high" (no learning)
  2. SOM                the professor's method: which map region are we in, how often did a peak follow?
  3. SOM on PCA scores  the same SOM, but the signals are first squeezed with PCA (90 % of the information kept)
  4. Linear model       the simplest model that learns (logistic regression)
  5. Neural network     two hidden layers, average of 5 networks

Run it with:  python ai/ai_early_warning.py        (takes 1 to 3 minutes)
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from ai_common import DATA, FIGURES, Som, load_plant

LIMIT = 2.0             # mg/L: tank NH4 above this = a peak (our own limit, not the legal one)
AHEAD = 12              # look 12 steps of 10 minutes ahead = 2 hours
MIN_LEAD = 30           # minutes: a warning counts only if it comes at least this long before the peak
FALSE_PER_WEEK = 2      # every method may give at most this many false alarms per week
TEST_MONTHS = ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03"]


def make_inputs(plant):
    """One row every 10 minutes. The value at 12:00 is the average of 11:50 to 12:00: only the past, never the future."""
    ten = plant.resample("10min", label="right", closed="right").mean()
    x = {}

    def past(name, signal, steps):
        for k in steps:
            x[f"{name} -{k * 10}min"] = signal.shift(k)           # shift(k) = the value k steps ago

    past("flow", ten["inflow"], range(11))                        # Zulauf(t), Zulauf(t-1), ..., Zulauf(t-10)
    for k in [3, 6, 12]:
        x[f"flow change {k * 10}min"] = ten["inflow"] - ten["inflow"].shift(k)       # dZulauf/dt
    past("probe nh4", ten["inflow_nh4"], range(11))
    past("probe load", ten["inflow"] * ten["inflow_nh4"] / 1000, range(11))
    for lane in ["bl1", "bl2"]:
        air_on = (plant[f"{lane}_phase"] == 1).astype(float).resample("10min", label="right", closed="right").mean()
        past(f"{lane} nh4", ten[f"{lane}_nh4"], range(13))
        past(f"{lane} air on", air_on, range(0, 13, 2))
        past(f"{lane} air", ten[f"{lane}_air"], range(0, 10, 3))
        past(f"{lane} o2", ten[f"{lane}_o2"], [0, 3, 6])
        past(f"{lane} no3", ten[f"{lane}_no3"], [0, 3, 6])
        x[f"{lane} o2 setpoint"] = ten[f"{lane}_o2_set"]
    x = pd.DataFrame(x)
    x["temperature"] = ten[["bl1_temp", "bl2_temp"]].mean(axis=1)
    hour = x.index.hour + x.index.minute / 60
    x["clock sin"], x["clock cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)  # 23:50 is next to 00:00
    x["weekend"] = (x.index.dayofweek >= 5).astype(float)
    tank = ten[["bl1_nh4", "bl2_nh4"]].mean(axis=1, skipna=False)                    # both lanes together
    return x, tank


def peak_ahead(tank):
    """The answer to learn: 1 if tank NH4 reaches LIMIT within the next 2 hours, else 0. Free labels from time!"""
    future = pd.concat([tank.shift(-k) for k in range(1, AHEAD + 1)], axis=1)
    return (future.max(axis=1) >= LIMIT).astype(int), future.notna().all(axis=1)


def som_risk(train, answer, test):
    """SOM as a warning: how often did a peak follow when the plant was in this map region? (5 maps, averaged)"""
    risk = np.zeros(len(test))
    for seed in range(5):
        som = Som(seed=seed).fit(train)
        won = som.winner(train)
        rate = (np.bincount(won, answer, 81) + 5 * answer.mean()) / (np.bincount(won, minlength=81) + 5)
        risk += rate[som.winner(test)] / 5
    return risk


def network_risk(train, answer, test):
    """Five small neural networks (64 and 32 neurons); their average is steadier than one network."""
    risk = np.zeros(len(test))
    for seed in range(5):
        net = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=3, early_stopping=True, validation_fraction=0.15,
                            n_iter_no_change=6, batch_size=256, max_iter=40, random_state=seed)
        risk += net.fit(train, answer).predict_proba(test)[:, 1] / 5
    return risk


def find_peaks(tank):
    """The start of every peak: tank NH4 reaches LIMIT after at least 3 hours below it."""
    high = tank >= LIMIT
    high_before = high.shift(1, fill_value=False).rolling(18, min_periods=1).max() > 0
    return tank.index[high & ~high_before]


def score(risk, threshold, tank, peaks):
    """Share of peaks warned at least MIN_LEAD minutes before, false alarms per week, and the lead times."""
    alarm = (risk >= threshold) & (tank < LIMIT)
    leads = []
    for peak in peaks:
        window = alarm.loc[peak - pd.Timedelta(minutes=180):peak - pd.Timedelta(minutes=MIN_LEAD)]
        if window.any():
            leads.append((peak - window.index[window.to_numpy()][0]).total_seconds() / 60)
    alarm_before = alarm.shift(1, fill_value=False).rolling(6, min_periods=1).max() > 0
    starts = tank.index[alarm & ~alarm_before]                    # a new alarm after one quiet hour
    false = sum(not (tank.loc[s:s + pd.Timedelta(minutes=180)] >= LIMIT).any() for s in starts)
    weeks = len(tank) / (6 * 24 * 7)
    return len(leads) / len(peaks), false / weeks, leads


def best_with_few_false_alarms(risk, tank, peaks):
    """The best this method can do with at most FALSE_PER_WEEK false alarms. Same rule for every method."""
    best = (0.0, 0.0, [], 1.0)
    for threshold in np.quantile(risk.dropna(), np.linspace(0.6, 0.9995, 120)):
        caught, false, leads = score(risk, threshold, tank, peaks)
        if false <= FALSE_PER_WEEK and caught > best[0]:
            best = (caught, false, leads, threshold)
    return best


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    x, tank = make_inputs(load_plant())
    answer, known = peak_ahead(tank)
    usable = x.notna().all(axis=1) & known
    probe = [c for c in x if c.startswith("probe")]
    no_probe = [c for c in x if c not in probe]                   # everything except the expensive inflow-NH4 probe
    now = ["flow -0min", "bl1 nh4 -0min", "bl2 nh4 -0min", "bl1 no3 -0min", "bl2 no3 -0min", "probe nh4 -0min",
           "probe load -0min", "temperature"]                     # SOM sees the plant as it is NOW, like in the thesis

    risks = {name: [] for name in ["Tank alarm", "SOM", "SOM on PCA scores", "Linear model", "Neural network",
                                "Neural network + NH4 probe"]}
    for month in TEST_MONTHS:
        start = pd.Timestamp(month + "-01", tz="UTC")
        end = start + pd.offsets.MonthBegin(1)
        train = usable & (tank < LIMIT) & (x.index < start - pd.Timedelta(hours=3))   # only the months before
        test = usable & (x.index >= start) & (x.index < end)                          # a month nobody has seen
        y = answer[train].to_numpy()

        def scaled(columns):
            scaler = StandardScaler().fit(x.loc[train, columns])
            return scaler.transform(x.loc[train, columns]), scaler.transform(x.loc[test, columns])

        a, b = scaled(no_probe)
        a_all, b_all = scaled(list(x))
        a_now, b_now = scaled(now)
        pca = PCA(0.9).fit(a_now)
        results = [tank[test].to_numpy(), som_risk(a_now, y, b_now), som_risk(pca.transform(a_now), y, pca.transform(b_now)),
                   LogisticRegression(C=0.01, max_iter=1000).fit(a, y).predict_proba(b)[:, 1],
                   network_risk(a, y, b), network_risk(a_all, y, b_all)]
        for name, risk in zip(risks, results):
            risks[name].append(pd.Series(risk, x.index[test]))
        print(f"{month}: learned from {len(y):,} examples, tested on {test.sum():,}")
    risks = pd.DataFrame({name: pd.concat(parts) for name, parts in risks.items()})

    every = pd.date_range(risks.index.min(), risks.index.max(), freq="10min")
    risks, level = risks.reindex(every), tank.reindex(every)
    peaks = find_peaks(level)
    judged = (level < LIMIT) & risks.notna().all(axis=1)
    print(f"\n{len(peaks)} real NH4 peaks above {LIMIT} mg/L in {len(every) / 1008:.0f} weeks")
    print(f"Every method may give at most {FALSE_PER_WEEK} false alarms per week:\n")
    print(f"{'method':<28}{'peaks caught':>13}{'typical lead':>14}{'score (AP)':>12}")
    table, chosen = {}, {}
    for name in risks:
        caught, false, leads, threshold = best_with_few_false_alarms(risks[name], level, peaks)
        ap = average_precision_score(answer.reindex(every)[judged], risks.loc[judged, name])
        lead = np.median(leads) if leads else np.nan
        table[name] = {"caught_pct": 100 * caught, "lead_min": lead, "false_per_week": false, "ap": ap}
        chosen[name] = threshold
        print(f"{name:<28}{caught:>12.0%} {lead:>10.0f} min{ap:>12.2f}")
    table = pd.DataFrame(table).T.round(2)
    table.to_csv(DATA / "ai_warning_scores.csv", index_label="method")
    risks.assign(tank_nh4=level).rename_axis("timestamp").to_parquet(DATA / "ai_warning.parquet")

    # The picture: the comparison, and one real peak
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5), width_ratios=[1, 1.4])
    show = ["Tank alarm", "SOM", "SOM on PCA scores", "Linear model", "Neural network"]
    bars = left.barh(show, table.loc[show, "caught_pct"], color=["#9aa5b1"] * 3 + ["#7fb3d5", "#1d4e89"])
    left.bar_label(bars, fmt="%.0f %%", padding=4)
    left.invert_yaxis()
    left.set_xlim(0, 100)
    left.set_xlabel(f"Peaks caught at least {MIN_LEAD} min before (%)")
    left.set_title(f"Same rule for all: max. {FALSE_PER_WEEK} false alarms per week")

    net, threshold = risks["Neural network"], chosen["Neural network"]
    leads = {}
    for peak in peaks:                                            # find a typical peak to show
        _, _, lead = score(net, threshold, level, [peak])
        if lead:
            leads[peak] = lead[0]
    middle = np.median(list(leads.values()))
    peak = min(leads, key=lambda p: abs(leads[p] - middle))
    view = slice(peak - pd.Timedelta(hours=8), peak + pd.Timedelta(hours=5))
    right.plot(level[view].index, level[view], color="tab:green", label="Tank NH4 (mg/L)")
    right.axhline(LIMIT, color="tab:green", linestyle=":", linewidth=1)
    right.set_ylabel("Tank NH4 (mg/L)")
    warn = peak - pd.Timedelta(minutes=leads[peak])
    right.axvline(warn, color="#1d4e89", label=f"AI warning, {leads[peak]:.0f} min before")
    right.axvline(peak, color="tab:red", linestyle="--", label="Peak starts")
    right.legend(loc="upper left")
    right.set_title(f"A typical case: {peak:%d %b %Y}")
    right.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "ai_warning.png", dpi=120)
    print(f"\nSaved {FIGURES / 'ai_warning.png'}, ai_warning.parquet and ai_warning_scores.csv")
    plt.show()


if __name__ == "__main__":
    main()
