# Step 5: Autoencoder vs SOM, a fair comparison

**Question:** would an autoencoder find better plant states than the SOM?
**Answer on this dataset:** no. Autoencoder + k-means gives the least clear and least stable states. The SOM stays, and the key energy finding holds whichever method is used.

| | |
| --- | --- |
| Input | `outputs/day_states.csv` (242 days, 7 group-A features), scaling from `outputs/som_model.json` |
| Code | `src/compare_autoencoder.py` (uses scikit-learn) |
| Run | `python src/compare_autoencoder.py` · Docker: `docker compose run --rm pipeline python src/compare_autoencoder.py` |
| Output | `ae_comparison.csv`, `ae_comparison_per_seed.csv`, `ae_day_scores.csv`, `fig13_ae_latent.png`, `fig14_ae_anomaly.png` |

## 5.1 What an autoencoder is

A neural network trained to **output its own input** through a narrow middle layer (the "bottleneck"):

```
7 features → 6 → 2 → 6 → 7 features (copy of the input)
                 ↑
          latent space: 2 numbers per day
```

- To rebuild the 7 features from only 2 numbers, the network must learn the main patterns in the data.
- **Latent space:** the 2 middle numbers. Similar days get similar latent numbers.
- **Reconstruction error:** how badly a day is rebuilt. High = unusual day (anomaly).
- An autoencoder gives **no states by itself**: we run k-means on the latent numbers.

Settings: tanh activation, L-BFGS solver, L2 penalty 0.001, 10 random seeds.

## 5.2 Three methods, same data, k = 4 states

| Method | Silhouette (feature space, higher = clearer groups) | Stability between seeds (ARI, 1 = identical) | Agreement with SOM states (ARI) |
| --- | --- | --- | --- |
| **SOM + Ward (ours)** | 0.313 | 0.76 | 1 |
| **k-means only** (no network) | **0.367** | **1.00** | 0.75 |
| **Autoencoder + k-means** | 0.270 | 0.52 (worst pair 0.15) | 0.52 |

How to read it:

- **The autoencoder is the weakest:** least clear groups and **unstable**. With another random seed the days are grouped quite differently (worst case ARI 0.15 ≈ almost a different result).
- The autoencoder's own silhouette, measured in its latent space, is 0.52. That looks good, but it's flattering: k-means optimised exactly that space. Measured in the real feature space it is 0.27.
- **Why it struggles:** 242 days is very little data for a neural network, and squeezing 7 features into 2 numbers loses 17 % of the information (83 % variance explained).
- **Honest finding about the SOM:** plain k-means gives slightly clearer and fully stable groups, and they agree well with the SOM (ARI 0.75). The SOM's advantage is not better clusters. Its advantages are:
    - the **map**: a picture of all conditions, neighbouring states, and the plant's path
    - **novelty** relative to the map
    - it is Prof. Kern's method
- SOM + Ward also has a built-in handicap: each state must be one connected area on the map.

## 5.3 Do the autoencoder clusters make process sense?

Cross-table, seed 0: rows = SOM state, columns = autoencoder cluster.

| | AE 0 | AE 1 | AE 2 | AE 3 |
| --- | --- | --- | --- | --- |
| S0 rain | 9 | 0 | 2 | **35** |
| S1 cold & wet | 11 | 0 | 0 | **40** |
| S2 cool & dry | **62** | 26 | 0 | 0 |
| S3 summer | **35** | 0 | 22 | 0 |

- AE 3 merges **rain and cold & wet** (both high flow).
- AE 0 is a large mixed group (117 days) of dry winter and summer days.
- AE 1 = dry days with very slow nitrification. AE 2 = hot summer days with slow denitrification.
- Fewer, broader groups, and they change with the seed. The SOM states are easier to explain.

## 5.4 The key energy finding holds with every method

Aerated lane-hours per kg NH₄-N, autoencoder clusters:

| AE cluster | Intermittent days | Continuous days |
| --- | --- | --- |
| 0 | 0.165 (98 d) | 0.292 (19 d) |
| 1 | 0.159 (24 d) | 0.258 (2 d) |
| 3 | 0.139 (66 d) | 0.242 (9 d) |

As with the SOM states: **in the same conditions, continuous aeration needs ~1.6–1.8× more aeration per kg N.** This is the strongest result of the project, and it does not depend on the clustering method.

## 5.5 Anomaly score: reconstruction error vs SOM novelty

- Rank correlation **0.72**: both mostly agree which days are unusual.
- **Autoencoder top days:** 23 Oct, 9 Sep, 27 Oct, 10 Nov 2025, 10 Feb 2026. All are **real rain or high-flow days** (inflow up to 615, flow peaks), not sensor faults.
- **SOM top day: 2 Aug 2025**, novelty 0.78, above the 0.58 limit. That is the day with the frozen inflow-NH₄ analyzer and the nitrate analyzer at 0 (see Step 1). The autoencoder ranks it only 34th of 242.
- Limit of this test: the worst sensor faults are already removed by cleaning, and days with < 80 % data are skipped. So a daily autoencoder cannot show what it would do on raw faulty data.

## 5.6 Conclusion and where an autoencoder still makes sense

**Keep SOM + Ward for the states.** It gives a map, a path and novelty that are easy to explain, and it is the supervisor's method. Report k-means as the baseline that confirms the states.

An autoencoder is worth trying where there is much more data:

1. **Sensor-fault detection on raw hourly or minute data** (≈ 350,000 minutes), checked against the known faults in Step 1.
2. **Early peak-load detection** with an LSTM autoencoder on inflow sequences t…t-40 (the poster's goal).
