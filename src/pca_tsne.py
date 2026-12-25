"""
STEP 4 - EXPLORE: correlation matrix -> PCA -> t-SNE on the window features.

  1. clip outliers (0.5 / 99.5 % per feature)  -> sensor spikes don't dominate
  2. standardise (mean 0, std 1)               -> mg/L, degC and Nm3/h become comparable
  3. correlation matrix (= covariance of standardised data)
  4. PCA: explained variance (scree) + loadings (which signal builds which component)
  5. t-SNE: 2-D picture of similar windows, coloured by temperature / aeration mode / month

Feature sets:
  tank    = TANK + OPERATION, all windows, all 14 months (no inflow needed)
  process = TANK + RATES + INFLOW, intermittent windows with inflow (Aug 2025 - Mar 2026)

Run:  python src/pca_tsne.py 3h tank        (window: 1h, 3h, 6h, 1D; set: tank or process)
Out:  outputs/pca_<window>_<set>_*.png / .csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import TANK, RATES, INFLOW, OPERATION

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SETS = {"tank": TANK + ["aer_share", "air_mean", "o2_mean"],
        "process": TANK + RATES + INFLOW}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def prepare(w: str, name: str):
    f = pd.read_csv(OUT / f"features_{w}.csv", parse_dates=["start"])
    cols = SETS[name]
    if name == "process":
        f = f[f["mode"] == "intermittent"]
    f = f.dropna(subset=cols).reset_index(drop=True)
    X = f[cols].clip(f[cols].quantile(0.005), f[cols].quantile(0.995), axis=1)
    Z = StandardScaler().fit_transform(X)
    return f, cols, Z


def run(w: str, name: str, tsne: bool = True) -> dict:
    f, cols, Z = prepare(w, name)
    tag = f"{w}_{name}"

    # correlation matrix
    C = pd.DataFrame(Z, columns=cols).corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right"); ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{C.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, shrink=.8); ax.set_title(f"Correlation matrix ({w} windows, {name} set)", loc="left")
    fig.tight_layout(); fig.savefig(OUT / f"pca_{tag}_corr.png", dpi=150); plt.close()

    # PCA
    pca = PCA().fit(Z)
    ev = pca.explained_variance_ratio_
    load = pd.DataFrame(pca.components_[:3].T, index=cols, columns=["PC1", "PC2", "PC3"])
    load.round(3).to_csv(OUT / f"pca_{tag}_loadings.csv")
    P = pca.transform(Z)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].bar(range(1, len(ev) + 1), ev * 100, color="#2b6cb0")
    ax[0].plot(range(1, len(ev) + 1), np.cumsum(ev) * 100, "o-", color="#c05621", label="cumulative")
    ax[0].set_xlabel("component"); ax[0].set_ylabel("% variance explained"); ax[0].legend()
    ax[0].set_title("A  Scree plot", loc="left")
    im = ax[1].imshow(load.values, cmap="RdBu_r", vmin=-.7, vmax=.7, aspect="auto")
    ax[1].set_yticks(range(len(cols)), cols); ax[1].set_xticks(range(3), load.columns)
    for i in range(len(cols)):
        for j in range(3):
            ax[1].text(j, i, f"{load.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax[1].set_title("B  Loadings (which signal builds which PC)", loc="left")
    sc = ax[2].scatter(P[:, 0], P[:, 1], c=f["temp"], s=4, cmap="coolwarm", alpha=.6)
    fig.colorbar(sc, ax=ax[2], label="temperature [°C]")
    ax[2].set_xlabel(f"PC1 ({ev[0]*100:.0f} %)"); ax[2].set_ylabel(f"PC2 ({ev[1]*100:.0f} %)")
    ax[2].set_title("C  Windows on PC1/PC2", loc="left")
    fig.tight_layout(); fig.savefig(OUT / f"pca_{tag}.png", dpi=150); plt.close()

    res = {"window": w, "set": name, "rows": len(f), "features": len(cols),
           "PC1_%": round(ev[0] * 100, 1), "PC2_%": round(ev[1] * 100, 1),
           "PC1+2_%": round(ev[:2].sum() * 100, 1),
           "n_PC_for_80%": int(np.searchsorted(np.cumsum(ev), 0.8) + 1)}

    # t-SNE (non-linear 2-D map; only for looking, not for measuring distances)
    if tsne:
        idx = np.random.default_rng(0).choice(len(Z), min(6000, len(Z)), replace=False)
        T = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(Z[idx])
        g = f.iloc[idx]
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
        a = ax[0].scatter(T[:, 0], T[:, 1], c=g["temp"], s=3, cmap="coolwarm"); fig.colorbar(a, ax=ax[0], label="°C")
        ax[0].set_title("t-SNE coloured by temperature", loc="left")
        if name == "process":       # only intermittent windows here -> colour by inflow (rain) instead
            q = ax[1].scatter(T[:, 0], T[:, 1], c=np.log10(g["inflow_mean"].clip(lower=1)), s=3, cmap="viridis")
            fig.colorbar(q, ax=ax[1], label="log10 inflow"); ax[1].set_title("t-SNE coloured by inflow (rain = high)", loc="left")
        else:
            for mode, col in [("intermittent", "#2b6cb0"), ("continuous", "#c05621")]:
                k = (g["mode"] == mode).values
                ax[1].scatter(T[k, 0], T[k, 1], s=3, color=col, label=mode, alpha=.7)
            ax[1].legend(markerscale=4); ax[1].set_title("t-SNE coloured by aeration mode", loc="left")
        b = ax[2].scatter(T[:, 0], T[:, 1], c=g["start"].dt.month, s=3, cmap="twilight")
        fig.colorbar(b, ax=ax[2], label="month"); ax[2].set_title("t-SNE coloured by month", loc="left")
        for x in ax: x.set_xticks([]); x.set_yticks([])
        fig.tight_layout(); fig.savefig(OUT / f"tsne_{tag}.png", dpi=150); plt.close()
    return res


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "3h"
    name = sys.argv[2] if len(sys.argv) > 2 else "tank"
    print(run(w, name))
    print(pd.read_csv(OUT / f"pca_{w}_{name}_loadings.csv", index_col=0).to_string())
