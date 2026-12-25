"""
ai_states.py             AI part 4: WHICH STATE IS THE PLANT IN?   (PCA, SOM on PCA scores, K-means)

Every aeration cycle is described by 12 numbers (length, air, NH4, NO3, O2, ...). Many of them say nearly
the same: a longer cycle also has more air. PCA mixes the 12 numbers into a few new ones, the PCA SCORES,
so that the first scores keep as much of the information as possible. Then we look for groups = states.

Five ways to find 4 states are compared:
  SOM directly             the professor's way: SOM on the 12 numbers, then Ward clustering of the neurons
  SOM on 2 PCA scores      first PCA, then the same SOM and Ward
  SOM on 4 PCA scores      the same with more scores
  K-means directly         no map, just 4 centres
  K-means on 2 PCA scores  first PCA, then K-means

There is no "right answer" for states, so we ask two fair questions, 40 times, each time with half of the weeks:
  Repeatable?  Learn from one half, learn again from the other half. Do both find the same states?
               (adjusted Rand index: 1 = the same states, 0 = pure chance)
  Useful?      Does the state tell us how high NH4 will be in the NEXT cycle, in weeks it has never seen?

Run it with:  python ai/ai_states.py               (takes about 1 minute)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from ai_common import DATA, FIGURES, Som

NUMBERS = ["length_min", "on_min", "air_m3", "temp", "nh4_start", "nh4_end_on", "nh4_max", "no3_end_on", "no3_end",
           "o2_mean_on", "nitrif_rate", "denit_rate"]
STATES = 4
REPEATS = 40
PEAK = 2.0                                       # mg/L, the same limit as in ai_early_warning.py
METHODS = {"SOM directly": ("som", None), "SOM on 2 PCA scores": ("som", 2), "SOM on 4 PCA scores": ("som", 4),
           "K-means directly": ("kmeans", None), "K-means on 2 PCA scores": ("kmeans", 2)}
COLORS = ["#7fb3d5", "#1d4e89", "#e0a030", "#c0392b"]


def load_cycles():
    """The good cycles, and for each one the highest NH4 of the next cycle in the same lane."""
    cycles = pd.read_parquet(DATA / "cycles.parquet")
    cycles = cycles[cycles["ok"] & cycles[NUMBERS].notna().all(axis=1)]
    cycles = cycles.sort_values(["lane", "start"]).reset_index(drop=True)
    cycles["next_nh4"] = cycles.groupby("lane")["nh4_max"].shift(-1)
    return cycles


def find_states(numbers, learn, method, scores, seed=0):
    """Learn states from the rows in `learn`, then give EVERY row its state number."""
    x = (numbers - numbers[learn].mean(axis=0)) / numbers[learn].std(axis=0)         # the same scale for all numbers
    if scores:
        x = PCA(scores).fit(x[learn]).transform(x)                                   # 12 numbers -> a few PCA scores
    if method == "kmeans":
        return KMeans(STATES, n_init=10, random_state=seed).fit(x[learn]).predict(x)
    som = Som(seed=seed).fit(x[learn])
    group = AgglomerativeClustering(STATES, linkage="ward").fit_predict(som.weights)     # 81 neurons -> 4 states
    return group[som.winner(x)]


def usefulness(state, target, learn):
    """Predict the next cycle's NH4 by the average of its state. 0 = useless, 1 = perfect. Judged on unseen rows."""
    known = np.isfinite(target)
    average = np.array([target[learn & known & (state == s)].mean() if (learn & known & (state == s)).any()
                        else target[learn & known].mean() for s in range(STATES)])
    test = ~learn & known
    error = (target[test] - average[state[test]]) ** 2
    return 1 - error.sum() / ((target[test] - target[learn & known].mean()) ** 2).sum()


def compare(numbers, target, week):
    """Both questions for every method, on the same random halves of the weeks."""
    rng = np.random.default_rng(1)
    weeks = np.unique(week)
    result = {name: {"repeatable": [], "useful": []} for name in METHODS}
    for n in range(REPEATS):
        half = np.isin(week, rng.choice(weeks, len(weeks) // 2, replace=False))
        for name, (method, scores) in METHODS.items():
            one = find_states(numbers, half, method, scores, seed=2 * n)           # a new random start every time
            two = find_states(numbers, ~half, method, scores, seed=2 * n + 1)
            result[name]["repeatable"].append(adjusted_rand_score(one, two))
            result[name]["useful"] += [usefulness(one, target, half), usefulness(two, target, ~half)]
    return pd.DataFrame({name: {k: np.mean(v) for k, v in r.items()} for name, r in result.items()}).T


def main():
    cycles = load_cycles()
    numbers = cycles[NUMBERS].to_numpy(float)
    everything = np.ones(len(cycles), bool)
    x = (numbers - numbers.mean(axis=0)) / numbers.std(axis=0)
    pca = PCA().fit(x)
    print(f"{len(cycles):,} good cycles. Information kept by the first PCA scores:")
    print("  " + "   ".join(f"{k}: {v:.0%}" for k, v in enumerate(pca.explained_variance_ratio_.cumsum()[:7], start=1)))
    print("\nWhat the first two scores are made of (far from 0 = important):")
    parts = pd.DataFrame(pca.components_[:2].T, index=NUMBERS, columns=["score 1", "score 2"])
    print(parts.round(2).to_string())

    week = cycles["start"].dt.strftime("%G-%V").to_numpy()
    table = compare(numbers, cycles["next_nh4"].to_numpy(float), week)
    print(f"\n{STATES} states, average of {REPEATS} random halves of the weeks (higher is better):")
    print(table.round(2).to_string())
    table.round(3).to_csv(DATA / "ai_state_methods.csv", index_label="method")

    # DBSCAN (named in the case study) looks for dense islands and decides the number of groups by itself
    scores = pca.transform(x)[:, :2]
    island = DBSCAN(eps=0.4, min_samples=20).fit_predict(scores)                      # -1 = belongs to no island
    sizes = pd.Series(island[island >= 0]).value_counts() / len(island)
    print(f"\nDBSCAN on 2 PCA scores: {len(sizes)} islands with " + " and ".join(f"{v:.0%}" for v in sizes)
          + f" of the cycles, {np.mean(island < 0):.0%} in no island. So the states have no sharp borders.")

    # The final states: the most repeatable method, on all cycles. State 1 = calm ... state 4 = most peaks ahead
    best = table["repeatable"].idxmax()
    state = find_states(numbers, everything, *METHODS[best])
    risk = (cycles["next_nh4"] > PEAK).groupby(state).mean()
    cycles["state"] = risk.rank().astype(int).to_numpy()[state]
    group = cycles.groupby("state")
    meaning = group[["length_min", "on_min", "air_m3", "temp", "nh4_max", "no3_end"]].mean().round(1)
    meaning.insert(0, "share_pct", (100 * group.size() / len(cycles)).round(0))
    meaning["next_peak_pct"] = (100 * group["next_nh4"].apply(lambda v: (v.dropna() > PEAK).mean())).round(1)
    print(f"\nThe states of the best method ({best}):")
    print(meaning.to_string())
    meaning.to_csv(DATA / "ai_state_meaning.csv")
    cycles.assign(score1=scores[:, 0], score2=scores[:, 1]).to_parquet(DATA / "ai_states.parquet")

    # The picture: the PCA map, the SOM on the PCA scores, the comparison, and the states per month
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    for s in range(1, STATES + 1):
        rows = cycles["state"] == s
        a.scatter(*scores[rows].T, s=4, color=COLORS[s - 1], label=f"state {s}")
    a.set_title("Every cycle as a dot: the PCA map")
    a.set_xlabel(f"PCA score 1 ({pca.explained_variance_ratio_[0]:.0%} of the information)")
    a.set_ylabel(f"PCA score 2 ({pca.explained_variance_ratio_[1]:.0%})")
    a.legend(markerscale=4)

    som = Som().fit(scores)
    winner = som.winner(scores)
    chance = (cycles["next_nh4"] > PEAK).groupby(winner).mean().reindex(range(som.size ** 2))
    image = b.imshow(100 * chance.to_numpy().reshape(som.size, som.size), cmap="Blues", origin="lower")
    fig.colorbar(image, ax=b, label="Next cycle above 2 mg/L NH4 (%)")
    b.set_title("SOM on 2 PCA scores: 81 neurons, dark = a peak often follows")
    b.set_xticks([]); b.set_yticks([])

    y = np.arange(len(table))
    for shift, column, color in [(-0.2, "repeatable", "#1d4e89"), (0.2, "useful", "#9aa5b1")]:
        c.bar_label(c.barh(y + shift, table[column], 0.38, color=color, label=f"{column}?"), fmt="%.2f", padding=3)
    c.set_yticks(y, table.index)
    c.invert_yaxis()
    c.set_xlim(0, 1)
    c.set_title("Which method finds the best states? (1 = perfect)")
    c.legend(loc="upper right")

    month = pd.crosstab(cycles["start"].dt.strftime("%Y-%m"), cycles["state"], normalize="index") * 100
    month.plot.bar(stacked=True, ax=d, color=COLORS, width=0.85, legend=False)
    d.set_title("How often each state happens, per month")
    d.set_xlabel("")
    d.set_ylabel("Share of cycles (%)")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "ai_states.png", dpi=120)
    print(f"\nSaved {FIGURES / 'ai_states.png'}, ai_states.parquet, ai_state_methods.csv and ai_state_meaning.csv")
    plt.show()


if __name__ == "__main__":
    main()
