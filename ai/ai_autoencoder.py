"""
ai_autoencoder.py        AI part 2: NOTICE THAT SOMETHING IS WRONG

Question: can the computer learn what a NORMAL aeration cycle looks like, and find faults by itself?

An autoencoder is a neural network that must copy its input through a very narrow middle:

  one cycle (192 numbers) -> 64 neurons -> 4 numbers -> 64 neurons -> the same cycle again

It can only squeeze a cycle into 4 numbers if it has understood the typical shape. We show it only
normal cycles from August to December 2025. A normal cycle is then rebuilt well. A strange cycle is
rebuilt badly, and that error is our fault alarm. Nobody tells it what a fault looks like.

Run it with:  python ai/ai_autoencoder.py          (takes about 1 minute)
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from ai_common import DATA, FIGURES, Som

SIGNALS = ["air", "o2", "nh4", "no3"]
POINTS = 24                       # points per phase: 24 while the air is on + 24 while it is off
FINGERPRINT = 4                   # the narrow middle: 4 numbers describe one cycle
LEARN_UNTIL = "2026-01-01"        # learn from cycles before this day, test on everything after it


def cycle_shapes(cycles, plant):
    """Every cycle as one row of 4 signals x 48 points, so that short and long cycles have the same size."""
    shapes = np.full((len(cycles), len(SIGNALS) * 2 * POINTS), np.nan)
    for lane in cycles["lane"].unique():
        values = plant[[f"{lane}_{s}" for s in SIGNALS]].to_numpy(float)
        rows = np.where(cycles["lane"] == lane)[0]
        first = plant.index.get_indexer(cycles["start"].iloc[rows])
        length = cycles["length_min"].iloc[rows].to_numpy(int)
        on = cycles["on_min"].iloc[rows].to_numpy(int)
        for row, a, n, o in zip(rows, first, length, on):
            piece = values[a:a + n]
            if np.isnan(piece).any():
                continue                                          # a hole in the data: leave this cycle empty
            where = np.concatenate([np.linspace(0, o - 1, POINTS), np.linspace(min(o, n - 1), n - 1, POINTS)])
            shapes[row] = np.concatenate([np.interp(where, np.arange(n), piece[:, k]) for k in range(len(SIGNALS))])
    return shapes


def known_faults(cycles, flags):
    """What our own rules found (cleaning step). Used ONLY to check the AI, never to train it."""
    frozen, impossible = np.zeros(len(cycles), int), np.zeros(len(cycles), int)
    for lane in cycles["lane"].unique():
        rows = np.where(cycles["lane"] == lane)[0]
        a = flags.index.get_indexer(cycles["start"].iloc[rows])
        b = flags.index.get_indexer(cycles["end"].iloc[rows])
        sensors = flags[[f"{lane}_{s}" for s in ["nh4", "no3", "o2", "temp"]]]
        for target, bad in [(frozen, flags[f"{lane}_o2"] == "frozen"), (impossible, sensors.eq("impossible").any(axis=1))]:
            total = bad.cumsum().to_numpy()
            target[rows] = total[b] - total[a]                    # bad minutes inside each cycle
    return pd.DataFrame({"Swapped phase signal": cycles["air_in_on_pct"] < 80, "Frozen data": frozen >= 10,
                         "Impossible values": impossible >= 1})


def train_autoencoder(normal, seed=0):
    """The network learns to output its own input. That is why input and answer are the same table."""
    net = MLPRegressor(hidden_layer_sizes=(64, FINGERPRINT, 64), activation="tanh", alpha=1e-3, early_stopping=True,
                       validation_fraction=0.1, n_iter_no_change=10, max_iter=200, batch_size=128,
                       learning_rate_init=2e-3, random_state=seed)
    return net.fit(normal, normal)


def fingerprint(net, x):
    """The 4 numbers in the narrow middle: run the network only up to its second layer."""
    for weights, bias in zip(net.coefs_[:2], net.intercepts_[:2]):
        x = np.tanh(x @ weights + bias)
    return x


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    plant = pd.read_parquet(DATA / "plant_minutes.parquet")       # the UNCLEANED table: the faults are still inside
    flags = pd.read_parquet(DATA / "flags.parquet")
    cycles = pd.read_parquet(DATA / "cycles.parquet")
    cycles = cycles[cycles["kind"] == "normal"].reset_index(drop=True)
    shapes = cycle_shapes(cycles, plant)
    complete = ~np.isnan(shapes).any(axis=1)
    cycles, shapes = cycles[complete].reset_index(drop=True), shapes[complete]
    faults = known_faults(cycles, flags)
    fine = cycles["ok"].to_numpy()                                # cycles without any known fault

    learn = fine & (cycles["start"] < pd.Timestamp(LEARN_UNTIL, tz="UTC")).to_numpy()
    middle = shapes[learn].mean(axis=0)
    size = np.repeat([shapes[learn][:, k * 48:(k + 1) * 48].std() for k in range(len(SIGNALS))], 48)
    x = (shapes - middle) / size                                  # all four signals on the same scale

    net = train_autoencoder(x[learn])
    linear = PCA(FINGERPRINT).fit(x[learn])                       # the classic method without a neural network
    som = Som().fit(x[learn])                                     # the professor's method
    scores = linear.transform(x)
    som_pca = Som().fit(scores[learn])                            # first PCA, then SOM on the PCA scores
    rebuilt = linear.inverse_transform(som_pca.weights[som_pca.winner(scores)])       # its neuron as a full cycle again
    errors = {"Autoencoder": ((x - net.predict(x)) ** 2).mean(axis=1),
              "PCA (linear)": ((x - linear.inverse_transform(linear.transform(x))) ** 2).mean(axis=1),
              "SOM": som.distance(x), "SOM on PCA": ((x - rebuilt) ** 2).mean(axis=1)}
    kept = 1 - errors["Autoencoder"][learn].sum() / (x[learn] ** 2).mean(axis=1).sum()
    print(f"Learned from {learn.sum():,} normal cycles. {FINGERPRINT} numbers keep {kept:.0%} of a cycle's shape.\n")

    # Fair comparison: every method may give a false alarm on 2 of 100 normal cycles it has never seen
    later = ~learn & fine
    print("Same rule for all: a false alarm on at most 2 % of the later normal cycles. Faults found:")
    print(f"{'':<34}" + "".join(f"{name:>15}" for name in errors))
    table = {}
    for name in faults:
        group = faults[name].to_numpy()
        label = f"{name} ({group.sum()} cycles)"
        table[label] = {m: 100 * (e[group] > np.quantile(e[later], 0.98)).mean() for m, e in errors.items()}
        print(f"{label:<34}" + "".join(f"{v:>13.0f} %" for v in table[label].values()))
    pd.DataFrame(table).T.round(1).to_csv(DATA / "ai_autoencoder_scores.csv", index_label="fault")

    # In real life the alarm level must come from the training months: 1 of 100 training cycles may be above it
    error = errors["Autoencoder"]
    level = np.quantile(error[learn], 0.99)
    out = cycles[["lane", "start", "ok"]].copy()
    out["error"], out["alarm"] = error, error > level
    for k, column in enumerate(fingerprint(net, x).T):
        out[f"f{k + 1}"] = column
    out.to_parquet(DATA / "ai_cycles.parquet")
    month = cycles["start"].dt.strftime("%Y-%m")
    found = out["alarm"][faults["Swapped phase signal"]].mean()
    print(f"\nWith the alarm level from the training months it finds {found:.0%} of the swapped cycles.")
    print("Alarms on normal cycles, per month (%). Rising = the plant slowly behaves differently, time to learn again:")
    print((100 * out["alarm"][fine].groupby(month[fine]).mean()).round(0).astype(int).to_string())

    # The picture: a normal cycle and its copy, a swapped cycle and its copy, and all errors over time
    fig = plt.figure(figsize=(14, 8))
    swapped = faults["Swapped phase signal"].to_numpy()
    examples = [("Normal cycle: the copy fits", np.where(later)[0]), ("Swapped phase: the copy fails", np.where(swapped)[0])]
    share = np.linspace(0, 100, 2 * POINTS)
    for i, (title, group) in enumerate(examples):
        pick = group[np.argsort(error[group])[len(group) // 2]]                       # the typical (median) one
        real, copy = shapes[pick], net.predict(x[[pick]])[0] * size + middle
        ax = fig.add_subplot(2, 2, i + 1)
        for k, color in [(1, "tab:blue"), (3, "tab:orange")]:
            ax.plot(share, real[k * 48:(k + 1) * 48], color=color, label=f"{SIGNALS[k].upper()} measured")
            ax.plot(share, copy[k * 48:(k + 1) * 48], color=color, linestyle="--", label=f"{SIGNALS[k].upper()} copy")
        ax.axvspan(0, 50, color="tab:blue", alpha=0.07)
        ax.set_title(f"{title}\n{cycles['lane'][pick]}, {cycles['start'][pick]:%d %b %Y %H:%M}")
        ax.set_xlabel("Position in the cycle (%), blue = phase says air on")
        ax.set_ylabel("mg/L")
        ax.legend(fontsize=8)
    ax = fig.add_subplot(2, 1, 2)
    for label, group, color in [("normal cycles", fine, "#9aa5b1"), ("swapped phase signal", swapped, "tab:red")]:
        ax.scatter(cycles["start"][group], error[group], s=4, color=color, label=label)
    ax.axhline(level, color="black", linestyle="--", linewidth=1, label="alarm level")
    ax.axvspan(cycles["start"].min(), pd.Timestamp(LEARN_UNTIL, tz="UTC"), color="tab:green", alpha=0.08)
    ax.set_yscale("log")
    ax.set_ylabel("Copy error (log scale)")
    ax.set_title("Copy error of every cycle (green = the months it learned from)")
    ax.legend(loc="upper left", markerscale=3)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "ai_autoencoder.png", dpi=120)
    print(f"\nSaved {FIGURES / 'ai_autoencoder.png'}, ai_cycles.parquet and ai_autoencoder_scores.csv")
    plt.show()


if __name__ == "__main__":
    main()
