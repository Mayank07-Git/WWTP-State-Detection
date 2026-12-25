"""
ai_plant_model.py        AI part 3: ASK "WHAT IF?"

Question: what would have happened if the plant had NOT aerated nonstop?

You cannot try this on a real plant just for fun. The professor's thesis used a hand-built simulation
model of a plant for it (ASM1), which takes a lot of expert work for every single plant. Here a neural
network learns the plant's behaviour directly from the data. It answers one small question:

  "The plant looks like this now, and the air is on (or off) for the next 30 minutes.
   How will NH4 and NO3 change, and how much air will flow?"

Then it feeds its own answer back in, 48 times in a row. That makes one simulated day.

It learns from August to January and is tested on February and March, which it has never seen.

Run it with:  python ai/ai_plant_model.py          (takes 1 to 3 minutes)
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from ai_common import DATA, FIGURES, load_plant

LANES = ["bl1", "bl2"]
DAY = 48                          # steps of 30 minutes in one day
WARM_UP = 8                       # the first 4 hours are not counted: the tank needs time to react to a new schedule
LEARN_UNTIL = pd.Timestamp("2026-02-01", tz="UTC")
TEST_DAYS = pd.date_range("2026-02-01", "2026-03-29", freq="1D", tz="UTC")
NONSTOP = 0.95                    # air on for more than 95 % of the day = a nonstop day
ON = 2                            # column number of "air on now" in the input table


def lane_table(plant, lane):
    """Inputs (now and the last 3 hours) and answers (30 minutes later) for one lane."""
    half_hour = plant.resample("30min").mean()
    now = plant.rolling(5, center=True, min_periods=3).median().resample("30min").first()     # median: no sensor noise
    flow, load = half_hour["inflow"] / 100, half_hour["inflow"] * half_hour["inflow_nh4"] / 1000
    air = plant[f"{lane}_air"]
    air_on = (air > 100).astype(float).where(air.notna()).resample("30min").mean()            # 1 = on, 0 = off
    x = {"nh4": now[f"{lane}_nh4"], "no3": now[f"{lane}_no3"], "on": air_on}
    x |= {f"on -{k}": air_on.shift(k) for k in [1, 2, 3]}
    x |= {"temperature": now[f"{lane}_temp"]}
    x |= {f"load -{k}": load.shift(k) for k in range(7)}
    x |= {f"flow -{k}": flow.shift(k) for k in range(7)}
    x = pd.DataFrame(x)
    hour = x.index.hour + x.index.minute / 60
    x["clock sin"], x["clock cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    x["lane 2"] = float(lane == "bl2")
    y = pd.DataFrame({"nh4": x["nh4"].shift(-1), "no3": x["no3"].shift(-1), "air": half_hour[f"{lane}_air"] / 1000})
    return x, y


def limit(state):
    """NH4 and NO3 can never be below what the analyzers can show, and never absurdly high."""
    return np.clip(state, [0.1, 0.05], [20, 30])


class PlantModel:
    """Neural networks that predict: change of NH4, change of NO3, and air flow, for the next 30 minutes."""

    def __init__(self, networks=5, rounds=3):
        self.networks, self.rounds = networks, rounds

    def predict(self, x):
        z = self.scale_x.transform(x)
        return self.scale_y.inverse_transform(np.mean([net.predict(z) for net in self.nets], axis=0))

    def learn(self, x, y, count):
        self.nets = [MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1, early_stopping=True, n_iter_no_change=6,
                                  batch_size=512, learning_rate_init=2e-3, max_iter=60, random_state=seed)
                     .fit(self.scale_x.transform(x), self.scale_y.transform(y)) for seed in range(count)]

    def fit(self, tables, until):
        """First learn single steps. Then let the model run freely and learn to correct its own mistakes."""
        parts, xs, ys = [], [], []
        for x, y in tables:
            good = (x.notna().all(axis=1) & y.notna().all(axis=1) & (x.index < until)).to_numpy()
            x, y = x.to_numpy(), y.to_numpy()
            change = np.column_stack([y[:, :2] - x[:, :2], y[:, 2]])
            xs.append(x[good]); ys.append(change[good]); parts.append((x, y, good))
        self.scale_x, self.scale_y = StandardScaler().fit(np.concatenate(xs)), StandardScaler().fit(np.concatenate(ys))
        for _ in range(self.rounds):
            self.learn(np.concatenate(xs), np.concatenate(ys), 1)
            for x, y, good in parts:
                starts = np.array([i for i in range(0, len(good) - DAY - 1, DAY // 2) if good[i:i + DAY + 1].all()])
                state = x[starts, :2].copy()
                for k in range(DAY):
                    row = x[starts + k].copy()
                    row[:, :2] = state                            # its own state, not the measured one
                    if k:                                         # the right answer FROM HERE leads back to reality
                        xs.append(row); ys.append(np.column_stack([y[starts + k, :2] - state, y[starts + k, 2]]))
                    state = limit(state + self.predict(row)[:, :2])
        self.learn(np.concatenate(xs), np.concatenate(ys), self.networks)
        return self

    def simulate(self, days, schedule=None):
        """Run whole days freely. schedule = list of 1 (on) and 0 (off) per 30 min; None = what the plant really did."""
        state, states, airs = days[:, 0, :2].copy(), [days[:, 0, :2]], []
        before = [days[:, 0, ON + j].copy() for j in (1, 2, 3)]
        for k in range(DAY):
            on = days[:, k, ON] if schedule is None else np.full(len(days), float(schedule[k % len(schedule)]))
            row = days[:, k].copy()
            row[:, :2], row[:, ON] = state, on
            for j in range(3):
                row[:, ON + 1 + j] = before[j]
            step = self.predict(row)
            state = limit(state + step[:, :2])
            states.append(state)
            airs.append(np.where(on < 0.02, 0, np.clip(step[:, 2], 0, 2.72)))         # no air when the air is off
            before = [on] + before[:2]
        return np.stack(states, 1), np.stack(airs, 1).sum(1) * 500                    # 1000 m3/h x half an hour = 500 m3


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    plant = load_plant()
    tables = [lane_table(plant, lane) for lane in LANES]
    model = PlantModel().fit(tables, LEARN_UNTIL)

    # Every complete test day of both lanes
    days, real, real_air, dates = [], [], [], []
    for lane, (x, y) in zip(LANES, tables):
        good = (x.notna().all(axis=1) & y.notna().all(axis=1)).to_numpy()
        for date in TEST_DAYS:
            i = x.index.get_loc(date)
            if good[i:i + DAY + 1].all():
                days.append(x.to_numpy()[i:i + DAY + 1]); real.append(x.to_numpy()[i:i + DAY + 1, :2])
                real_air.append(y["air"].to_numpy()[i:i + DAY].sum() * 500); dates.append((lane, date))
    days, real, real_air = np.stack(days), np.stack(real), np.array(real_air)
    nonstop = days[:, :DAY, ON].mean(axis=1) > NONSTOP
    print(f"Test: {len(days)} lane-days in February and March 2026, {nonstop.sum()} of them nonstop\n")

    # Test 1: is it a good copy of the plant? Compare with "today will be like yesterday"
    sim, sim_air = model.simulate(days)
    yesterday = np.full_like(real, np.nan)
    for n, (lane, date) in enumerate(dates):
        x = tables[LANES.index(lane)][0]
        i = x.index.get_loc(date) - DAY
        yesterday[n] = x.to_numpy()[i:i + DAY + 1, :2]
    print("Test 1: average error over a whole freely simulated day (mg/L)")
    for k, name in enumerate(["NH4", "NO3"]):
        ai, naive = np.nanmean(np.abs(sim - real)[:, 1:, k]), np.nanmean(np.abs(yesterday - real)[:, 1:, k])
        print(f"  {name}: plant model {ai:.2f}   'like yesterday' {naive:.2f}")

    # Test 2: cause and effect. Force nonstop air on ALL days: does it look like the REAL nonstop days?
    forced, forced_air = model.simulate(days, [1])
    counted = slice(WARM_UP, None)
    print("\nTest 2: air on nonstop, simulated on all days, against the days when the plant really did it")
    for name, states, air in [("simulated:", forced, forced_air), ("measured: ", real[nonstop], real_air[nonstop])]:
        nh4, no3 = states[:, counted].mean(axis=(0, 1))
        print(f"  {name} NH4 {nh4:.1f}  NO3 {no3:.1f}  air {air.mean():,.0f} m3 per day")

    # The question: replace nonstop air by normal cycles, on the real nonstop days
    print(f"\nWhat if the {nonstop.sum()} nonstop lane-days had run in cycles?")
    print(f"  {'schedule':<30}{'air m3/day':>12}{'saved':>8}{'NH4':>7}{'NH4 high':>10}{'NO3':>7}{'total N':>9}")
    rows = {}
    for name, schedule in {"nonstop (as it really ran)": None, "90 min on / 60 min off": [1, 1, 1, 0, 0],
                           "60 min on / 60 min off": [1, 1, 0, 0]}.items():
        states, air = model.simulate(days[nonstop], schedule)
        nh4, no3 = states[:, counted, 0].mean(), states[:, counted, 1].mean()
        high = np.quantile(states[:, counted, 0], 0.95)           # only 5 % of the time NH4 is above this
        rows[name] = {"air_m3_day": air.mean(), "nh4": nh4, "nh4_high": high, "no3": no3, "tin": nh4 + no3}
        saved = 1 - air.mean() / rows["nonstop (as it really ran)"]["air_m3_day"]
        rows[name]["saved_pct"] = 100 * saved
        print(f"  {name:<30}{air.mean():>12,.0f}{saved:>8.0%}{nh4:>7.2f}{high:>10.2f}{no3:>7.2f}{nh4 + no3:>9.2f}")
    normal = ~nonstop
    states = real[normal][:, counted]
    nh4, no3 = states.mean(axis=(0, 1))
    print(f"  {'(measured on normal days)':<30}{real_air[normal].mean():>12,.0f}{'':>8}{nh4:>7.2f}"
          f"{np.quantile(states[:, :, 0], 0.95):>10.2f}{no3:>7.2f}{nh4 + no3:>9.2f}")
    print(f"  (on normal days the air was on {days[normal][:, :DAY, ON].mean():.0%} of the time)")
    print("  NH4 high = NH4 is above this value only 5 % of the time.")
    print(f"  Careful: on normal days the model says only {np.quantile(sim[normal][:, counted, 0], 0.95):.2f} there: "
          "it makes high NH4 values too small.")
    pd.DataFrame(rows).T.round(2).to_csv(DATA / "ai_what_if.csv", index_label="schedule")

    # The picture: one typical simulated day, and the what-if result
    fig = plt.figure(figsize=(14, 9), layout="constrained")
    top, bottom = fig.subfigures(2, 1)
    errors = np.abs(sim - real)[:, 1:].mean(axis=(1, 2))
    probe_ok = real[:, :, 1].min(axis=1) > 0.2                    # skip days when the NO3 probe dropped to zero
    for i, (title, group) in enumerate([("a normal day", normal), ("a nonstop day", nonstop)]):
        group = np.where(group & probe_ok)[0]
        n = group[np.argsort(errors[group])[len(group) // 2]]                         # the typical (median) day
        ax = top.add_subplot(1, 2, i + 1)
        hours = np.arange(DAY + 1) / 2
        for k, (name, color) in enumerate([("NH4", "tab:green"), ("NO3", "tab:orange")]):
            ax.plot(hours, real[n, :, k], color=color, label=f"{name} measured")
            ax.plot(hours, sim[n, :, k], color=color, linestyle="--", label=f"{name} plant model")
        ax.set_title(f"Can the model copy {title}? ({dates[n][0]}, {dates[n][1]:%d %b %Y})")
        ax.set_xlabel("Hour of the day (the model sees NH4 and NO3 only at hour 0)")
        ax.set_ylabel("mg/L")
        ax.legend(fontsize=8)
    names = ["nonstop\n(as it ran)", "90 on / 60 off", "60 on / 60 off"]
    charts = [("air_m3_day", "Air per lane and day (m³)", "{:,.0f}"), ("nh4", "Tank NH4 (mg/L)", "{:.1f}"),
              ("tin", "Total N = NH4 + NO3 (mg/L)", "{:.1f}")]
    for i, (column, label, form) in enumerate(charts):
        ax = bottom.add_subplot(1, 3, i + 1)
        bars = ax.bar(names, [r[column] for r in rows.values()], color=["#9aa5b1", "#7fb3d5", "#1d4e89"])
        ax.bar_label(bars, fmt=form, padding=3)
        ax.margins(y=0.15)
        ax.set_title(label, fontsize=11)
    fig.suptitle("Learned plant model: trained August to January, tested on February and March 2026")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "ai_plant_model.png", dpi=120)
    print(f"\nSaved {FIGURES / 'ai_plant_model.png'} and ai_what_if.csv")
    plt.show()


if __name__ == "__main__":
    main()
