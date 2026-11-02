"""
STEP 4+5: SOM -> clustering -> plant states -> KPIs and setpoint suggestion per state.

Run:  python src/states.py
Needs: outputs/features_daily.csv (from features.py)
Writes:
  outputs/som_model.json        trained map + scaling + state per node + setpoint table (used ONLINE)
  outputs/day_states.csv        state of every day
  outputs/state_profile.csv     what each state looks like (group A features)
  outputs/state_kpis.csv        KPIs per state, intermittent vs continuous (group B)
  outputs/state_setpoints.csv   suggested DO setpoint and aeration share per state
  outputs/fig7..fig10 *.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from som import SOM, ward, silhouette, save_model
from features import FEATURES_A

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
LOG_FEATS = ["inflow", "peak_ratio"]       # skewed (rain days) -> log before scaling
SEED = 1
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# ------------------------------------------------------------------ 1. data -> scaled matrix
feat = pd.read_csv(OUT / "features_daily.csv", index_col=0, parse_dates=True)
feat = feat.dropna(subset=FEATURES_A)
A = feat[FEATURES_A].copy()
for c in LOG_FEATS:
    A[c] = np.log(A[c])
lo, hi = A.quantile(0.01).values, A.quantile(0.99).values      # robust min-max (Kern: 0..1)
X = np.clip((A.values - lo) / (hi - lo), 0, 1)
N = len(X)
print(f"days used: {N}, features: {FEATURES_A}")

# ------------------------------------------------------------------ 2. choose map size
print("\nmap size check (rule of thumb 5*sqrt(N) =", round(5 * np.sqrt(N)), "nodes)")
for side in (6, 8, 9, 11):
    s = SOM(side, side, X.shape[1], seed=SEED).train(X, iterations=8000)
    print(f"  {side}x{side}: quantization error {s.quantization_error(X):.3f}   topographic error {s.topographic_error(X):.3f}")
ROWS = COLS = 9
som = SOM(ROWS, COLS, X.shape[1], seed=SEED).train(X, iterations=8000)
node, dist = som.bmu(X)
print(f"chosen {ROWS}x{COLS}: QE {som.quantization_error(X):.3f}, TE {som.topographic_error(X):.3f}")

# ------------------------------------------------------------------ 3. cluster nodes -> states
print("\nWard clustering of the nodes (only neighbouring nodes may merge):")
res = {}
for k in range(3, 8):
    lab = ward(som.W, k, connect_pos=som.pos)
    res[k] = (lab, silhouette(X, lab[node]))
    print(f"  k={k}: silhouette of days {res[k][1]:.3f}")
K = 4                                             # best silhouette (0.31); k=5 only splits the rain state into warm/mild
node_state = res[K][0]
day_state = node_state[node]


# stability: same method, other random seeds -> do days end up together again?
def ari(a, b):
    """Adjusted Rand index: 1 = identical grouping, 0 = random."""
    from math import comb
    ct = pd.crosstab(a, b).values
    s_ij = sum(comb(int(v), 2) for v in ct.ravel())
    s_a = sum(comb(int(v), 2) for v in ct.sum(1)); s_b = sum(comb(int(v), 2) for v in ct.sum(0))
    exp = s_a * s_b / comb(len(a), 2)
    return (s_ij - exp) / (0.5 * (s_a + s_b) - exp)


aris = []
for sd in range(2, 7):
    s2 = SOM(ROWS, COLS, X.shape[1], seed=sd).train(X, iterations=8000)
    aris.append(ari(day_state, ward(s2.W, K, connect_pos=s2.pos)[s2.bmu(X)[0]]))
print(f"stability over 5 other seeds: adjusted Rand index {np.mean(aris):.2f} (min {np.min(aris):.2f})")

# ------------------------------------------------------------------ 4. describe the states
feat["state"] = day_state
feat["node"] = node
feat["novelty"] = dist
prof = feat.groupby("state")[FEATURES_A].median()
prof["days"] = feat.groupby("state").size()
prof["months"] = feat.groupby("state").apply(
    lambda g: ", ".join(g.index.strftime("%b").value_counts().head(3).index))


def name_state(r):
    """Readable name from the state's median features (check it against the plots!)."""
    if r.peak_ratio > 1.9:
        return "rain events (flow peaks)"
    if r.inflow > feat.inflow.quantile(0.7):
        return "cold & wet, diluted inflow" if r.temp < 13 else "wet, diluted inflow"
    if r.temp >= 16.5:
        return "warm & dry (summer)"
    return "cool & dry, concentrated inflow"


prof["name"] = [f"S{i}: " + name_state(r) for i, r in prof.iterrows()]
names = prof["name"].to_dict()
feat["state_name"] = feat["state"].map(names)
print("\nSTATE PROFILE (medians):")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(prof.round(2).to_string())

# ------------------------------------------------------------------ 5. KPIs per state
kpi_cols = ["aer_share", "aer_h_per_kgN", "over_aer", "do_sp", "do_plateau",
            "nh4_out", "nh4_out_p95", "no3_out", "tin_out"]
feat["mode"] = np.where(feat["continuous"] == 1, "continuous", "intermittent")
kpis = feat.groupby(["state", "mode"])[kpi_cols].mean()
kpis["days"] = feat.groupby(["state", "mode"]).size()
print("\nKPIs PER STATE AND MODE (means):")
print(kpis.round(2).to_string())

# ------------------------------------------------------------------ 6. setpoint suggestion per state
# Best practice inside each state: intermittent days, NH4 not worse than the state's typical day,
# then the 25 % with the lowest aeration per kg N. Their median settings become the suggestion.
rows = []
for s, g in feat.groupby("state"):
    gi = g[g["mode"] == "intermittent"].dropna(subset=["aer_h_per_kgN"])
    ok = gi[gi["nh4_out_p95"] <= gi["nh4_out_p95"].median() * 1.1]
    best = ok[ok["aer_h_per_kgN"] <= ok["aer_h_per_kgN"].quantile(0.25)]
    rows.append({"state": s, "name": names[s], "days": len(g), "best_days": len(best),
                 "suggest_mode": "intermittent",
                 "suggest_do_sp": round(best["do_sp"].median(), 2) if len(best) else np.nan,
                 "suggest_aer_share": round(best["aer_share"].median(), 1) if len(best) else np.nan,
                 "now_do_sp": round(g["do_sp"].mean(), 2),
                 "now_aer_share": round(g["aer_share"].mean(), 1),
                 "now_aer_h_per_kgN": round(g["aer_h_per_kgN"].mean(), 3),
                 "best_aer_h_per_kgN": round(best["aer_h_per_kgN"].median(), 3) if len(best) else np.nan,
                 "best_nh4_out_p95": round(best["nh4_out_p95"].median(), 2) if len(best) else np.nan})
sp = pd.DataFrame(rows).set_index("state")
sp["possible_saving_%"] = (100 * (1 - sp["best_aer_h_per_kgN"] / sp["now_aer_h_per_kgN"])).round(0)
print("\nSETPOINT SUGGESTION PER STATE:")
print(sp.drop(columns="name").to_string())

# ------------------------------------------------------------------ 7. save for online use
nov_limit = 1.2 * float(np.quantile(dist, 0.99))    # 20 % farther than 99 % of training days = 'unknown'
setpoints = {str(s): {"name": r["name"], "do_sp": None if pd.isna(r.suggest_do_sp) else float(r.suggest_do_sp),
                      "aer_share": None if pd.isna(r.suggest_aer_share) else float(r.suggest_aer_share),
                      "mode": r.suggest_mode} for s, r in sp.iterrows()}
save_model(OUT / "som_model.json", som, lo, hi, FEATURES_A, LOG_FEATS, node_state,
           {str(k): v for k, v in names.items()}, setpoints, nov_limit)
feat.round(4).to_csv(OUT / "day_states.csv")
prof.round(3).to_csv(OUT / "state_profile.csv")
kpis.round(3).to_csv(OUT / "state_kpis.csv")
sp.to_csv(OUT / "state_setpoints.csv")

# ------------------------------------------------------------------ 8. figures
cmap = plt.get_cmap("tab10")
colors = {s: cmap(s) for s in range(K)}

# fig7: U-matrix + state map + hit map
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
U = som.u_matrix()
im = ax[0].imshow(U, cmap="Greys"); ax[0].set_title("U-matrix (dark = border between groups)", loc="left")
fig.colorbar(im, ax=ax[0], shrink=0.8)
ax[1].imshow(node_state.reshape(ROWS, COLS), cmap="tab10", vmin=0, vmax=9)
for s in range(K):
    r, c = som.pos[node_state == s].mean(0)
    ax[1].text(c, r, f"S{s}", ha="center", va="center", fontsize=11, fontweight="bold", color="white")
ax[1].set_title(f"{K} states (Ward clustering of nodes)", loc="left")
hits = np.bincount(node, minlength=ROWS * COLS).reshape(ROWS, COLS)
im = ax[2].imshow(hits, cmap="Blues"); ax[2].set_title("Hit map (days per node)", loc="left")
fig.colorbar(im, ax=ax[2], shrink=0.8)
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "fig7_som_map.png", dpi=120); plt.close(fig)

# fig8: component planes
fig, ax = plt.subplots(1, len(FEATURES_A), figsize=(14, 2.6))
labels = {"temp": "Temperature", "inflow": "Inflow (log)", "nh4_in": "NH₄ in", "load_in": "NH₄ load",
          "peak_ratio": "Flow peaks (log)", "nit_rate": "Nitrification rate", "deni_rate": "Denitrif. rate"}
for i, c in enumerate(FEATURES_A):
    ax[i].imshow(som.W[:, i].reshape(ROWS, COLS), cmap="viridis", vmin=0, vmax=1)
    ax[i].set_title(labels[c], fontsize=8); ax[i].set_xticks([]); ax[i].set_yticks([])
fig.suptitle("Component planes: where each feature is high (yellow) or low (purple) on the map", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "fig8_component_planes.png", dpi=120); plt.close(fig)

# fig9: state timeline
fig, ax = plt.subplots(2, 1, figsize=(12, 4.5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
for s in range(K):
    d = feat.index[feat.state == s]
    ax[0].bar(d, 1, width=1, color=colors[s], label=names[s])
ax[0].set_yticks([]); ax[0].set_title("State of each day", loc="left")
ax[0].legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.05), frameon=False)
ax[1].plot(feat.index, feat.temp, color="k", lw=1, label="temperature °C")
ax2 = ax[1].twinx(); ax2.plot(feat.index, feat.inflow, color="grey", lw=0.8, alpha=0.6)
ax2.set_ylabel("inflow", color="grey"); ax[1].set_ylabel("temperature °C")
cont = feat.index[feat.continuous == 1]
for d in cont:
    ax[1].axvspan(d, d + pd.Timedelta("1D"), color="red", alpha=0.08, lw=0)
ax[1].set_title("Temperature (black), inflow (grey), continuous-aeration days (red)", loc="left")
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
fig.tight_layout(); fig.savefig(OUT / "fig9_state_timeline.png", dpi=120); plt.close(fig)

# fig10: energy proxy per state, intermittent vs continuous
fig, ax = plt.subplots(figsize=(9, 3.4))
for i, s in enumerate(range(K)):
    for j, mode in enumerate(["intermittent", "continuous"]):
        v = feat[(feat.state == s) & (feat["mode"] == mode)]["aer_h_per_kgN"].dropna()
        if len(v):
            ax.bar(i + (j - 0.5) * 0.38, v.mean(), width=0.36, color=colors[s], alpha=1 if j == 0 else 0.45,
                   hatch=None if j == 0 else "//", edgecolor="k", lw=0.3)
            ax.text(i + (j - 0.5) * 0.38, v.mean() + 0.005, f"{v.mean():.2f}\n({len(v)} d)", ha="center", fontsize=7)
ax.set_ylim(0, feat.groupby(["state", "mode"])["aer_h_per_kgN"].mean().max() * 1.25)
ax.set_xticks(range(K)); ax.set_xticklabels([f"S{s}" for s in range(K)])
ax.set_ylabel("aerated lane-h per kg NH₄-N")
ax.set_title("Energy proxy per state: solid = intermittent days, hatched = continuous days (lower = better)", loc="left")
fig.tight_layout(); fig.savefig(OUT / "fig10_kpi_per_state.png", dpi=120); plt.close(fig)
print("\nfigures written")
