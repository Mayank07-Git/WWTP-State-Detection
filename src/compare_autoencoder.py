"""
Step 5 (comparison): autoencoder + k-means vs. SOM + Ward, on exactly the same daily features.

Question: would an autoencoder find better plant states than the SOM?
Three methods, same 7 group-A features, same scaling (from som_model.json):
  A) SOM + Ward              (our method, from states.py)
  B) k-means directly         (baseline: no neural network at all)
  C) autoencoder + k-means    (7 -> 6 -> 2 -> 6 -> 7 network; k-means on the 2 latent numbers)
Plus: the autoencoder's reconstruction error as an anomaly score, compared with SOM novelty.

Run after the pipeline:  python src/compare_autoencoder.py
Writes: outputs/ae_comparison.csv, outputs/ae_day_scores.csv, outputs/fig13_ae_latent.png, outputs/fig14_ae_anomaly.png
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
K = 4
SEEDS = range(10)

# ------------------------------------------------------------------ same data, same scaling as the SOM
model = json.load(open(OUT / "som_model.json"))
feats, logf = model["features"], model["log_features"]
lo, hi = np.array(model["lo"]), np.array(model["hi"])
days = pd.read_csv(OUT / "day_states.csv", index_col=0, parse_dates=True)   # has SOM state + novelty
A = days[feats].copy()
for c in logf:
    A[c] = np.log(A[c])
X = np.clip((A.values - lo) / (hi - lo), 0, 1)
som_lab = days["state"].values
print(f"{len(X)} days x {X.shape[1]} features")


# ------------------------------------------------------------------ autoencoder
def train_ae(seed):
    """Autoencoder = a network trained to output its own input through a 2-number bottleneck."""
    ae = MLPRegressor(hidden_layer_sizes=(6, 2, 6), activation="tanh", solver="lbfgs",
                      alpha=1e-3, max_iter=5000, random_state=seed)
    ae.fit(X, X)
    return ae


def encode(ae, X):
    """Run only the first half of the network (input -> 6 -> 2): the 2 latent numbers per day."""
    h = X
    for W, b in list(zip(ae.coefs_, ae.intercepts_))[:2]:
        h = np.tanh(h @ W + b)
    return h


rows, ae_labels, kmeans_labels = [], [], []
for seed in SEEDS:
    ae = train_ae(seed)
    Z = encode(ae, X)
    rec_err = ((ae.predict(X) - X) ** 2).mean(1)
    lab_ae = KMeans(K, n_init=20, random_state=seed).fit_predict(Z)
    lab_km = KMeans(K, n_init=20, random_state=seed).fit_predict(X)
    ae_labels.append(lab_ae); kmeans_labels.append(lab_km)
    rows.append({"seed": seed, "ae_reconstruction_mse": rec_err.mean(),
                 "variance_explained_%": 100 * (1 - ((ae.predict(X) - X) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()),
                 "sil_ae_in_features": silhouette_score(X, lab_ae),
                 "sil_ae_in_latent": silhouette_score(Z, lab_ae),
                 "sil_kmeans_in_features": silhouette_score(X, lab_km),
                 "ari_ae_vs_som": adjusted_rand_score(som_lab, lab_ae),
                 "ari_kmeans_vs_som": adjusted_rand_score(som_lab, lab_km)})
    if seed == 0:
        Z0, rec0, lab0, ae0 = Z, rec_err, lab_ae, ae
per_seed = pd.DataFrame(rows)


def mean_pairwise_ari(labels):
    a = [adjusted_rand_score(labels[i], labels[j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
    return float(np.mean(a)), float(np.min(a))


stab_ae, stab_ae_min = mean_pairwise_ari(ae_labels)
stab_km, stab_km_min = mean_pairwise_ari(kmeans_labels)
summary = pd.DataFrame({
    "SOM + Ward (ours)": {"silhouette (feature space)": silhouette_score(X, som_lab),
                          "stability ARI between seeds": 0.76,          # from states.py (5 seeds)
                          "agreement with SOM states (ARI)": 1.0},
    "k-means only": {"silhouette (feature space)": per_seed.sil_kmeans_in_features.mean(),
                     "stability ARI between seeds": stab_km,
                     "agreement with SOM states (ARI)": per_seed.ari_kmeans_vs_som.mean()},
    "autoencoder + k-means": {"silhouette (feature space)": per_seed.sil_ae_in_features.mean(),
                              "stability ARI between seeds": stab_ae,
                              "agreement with SOM states (ARI)": per_seed.ari_ae_vs_som.mean()},
}).T.round(3)
pd.set_option("display.width", 200)
print("\nCOMPARISON (k = 4, 10 seeds for k-means and autoencoder):")
print(summary.to_string())
print(f"\nautoencoder: reconstruction explains {per_seed['variance_explained_%'].mean():.0f} % of the variance "
      f"(2 latent numbers for 7 features); silhouette measured in its own latent space: "
      f"{per_seed.sil_ae_in_latent.mean():.2f} (flattering, k-means optimised it there)")
print(f"stability min ARI: k-means {stab_km_min:.2f}, autoencoder {stab_ae_min:.2f}")
summary.to_csv(OUT / "ae_comparison.csv")
per_seed.round(4).to_csv(OUT / "ae_comparison_per_seed.csv", index=False)

# ------------------------------------------------------------------ what do the AE clusters mean? same KPI story?
days["ae_cluster"] = lab0
print("\nCROSS-TABLE seed 0: rows = SOM state, columns = autoencoder cluster")
print(pd.crosstab(days["state"], days["ae_cluster"]).to_string())
prof = days.groupby("ae_cluster")[feats].median().round(2)
prof["days"] = days.groupby("ae_cluster").size()
print("\nAUTOENCODER CLUSTERS, medians:")
print(prof.to_string())
days["mode"] = np.where(days["continuous"] == 1, "continuous", "intermittent")
kp = days.groupby(["ae_cluster", "mode"])["aer_h_per_kgN"].agg(["mean", "count"]).round(3)
print("\naerated lane-h per kg N, per autoencoder cluster and mode:")
print(kp.to_string())

# ------------------------------------------------------------------ anomaly score: reconstruction error vs SOM novelty
days["ae_rec_error"] = rec0
rho = days[["ae_rec_error", "novelty"]].rank().corr().iloc[0, 1]
print(f"\nANOMALY: rank correlation reconstruction error vs SOM novelty = {rho:.2f}")
top = days.sort_values("ae_rec_error", ascending=False).head(10)
print("10 most unusual days for the autoencoder:")
print(top[["ae_rec_error", "novelty", "state"] + feats].round(2).to_string())
days[["state", "ae_cluster", "novelty", "ae_rec_error"]].round(4).to_csv(OUT / "ae_day_scores.csv")

# ------------------------------------------------------------------ figures
cmap = plt.get_cmap("tab10")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for s in sorted(days.state.unique()):
    m = som_lab == s
    ax[0].scatter(Z0[m, 0], Z0[m, 1], s=14, color=cmap(s), label=f"S{s}")
ax[0].set_title("Autoencoder latent space, coloured by SOM state", loc="left", fontsize=10)
ax[0].legend(fontsize=8, frameon=False)
for c in range(K):
    m = lab0 == c
    ax[1].scatter(Z0[m, 0], Z0[m, 1], s=14, color=plt.get_cmap("Set2")(c), label=f"AE cluster {c}")
ax[1].set_title("Same points, coloured by autoencoder + k-means cluster", loc="left", fontsize=10)
ax[1].legend(fontsize=8, frameon=False)
for a in ax:
    a.set_xlabel("latent 1"); a.set_ylabel("latent 2")
fig.tight_layout(); fig.savefig(OUT / "fig13_ae_latent.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(days.index, days.ae_rec_error / days.ae_rec_error.max(), label="autoencoder reconstruction error (scaled)")
ax.plot(days.index, days.novelty / days.novelty.max(), label="SOM novelty (scaled)", alpha=0.7)
for d in top.index[:5]:
    ax.annotate(d.strftime("%d %b"), (d, days.loc[d, "ae_rec_error"] / days.ae_rec_error.max()),
                fontsize=7, xytext=(0, 4), textcoords="offset points", ha="center")
ax.set_title(f"Unusual days: autoencoder vs SOM (rank correlation {rho:.2f})", loc="left", fontsize=10)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig14_ae_anomaly.png", dpi=120); plt.close(fig)
print("\nfigures written")
