# Step 3: SOM, 4 plant states, KPIs and suggested setpoints per state

**Goal:** group the days into a few plant states with a Self-Organizing Map (method of Kern et al. 2011), then measure energy per state and derive a setpoint suggestion per state.

| | |
| --- | --- |
| Input | `outputs/features_daily.csv` (group A features) |
| Code | `src/som.py` (algorithm), `src/states.py` (this step) |
| Run | `python src/states.py` |
| Output | `outputs/som_model.json` (**used online**), `day_states.csv`, `state_profile.csv`, `state_kpis.csv`, `state_setpoints.csv`, `fig7`–`fig10` |

## 3.1 Preparing the input

1. The 7 group-A features of 242 days.
2. `inflow` and `peak_ratio` → log, because rain days are extreme.
3. Scale each feature to 0–1 between its 1st and 99th percentile (robust min-max, as in Kern et al.). Without scaling, inflow (~200) would dominate the nitrification rate (~0.3).

## 3.2 The SOM (`som.py`)

Written in plain numpy, because the team laptops block `pip.exe` and the algorithm is short.

1. **Init:** spread the nodes along the 2 main directions of the data (PCA).
2. **Train**, 8,000 times: take a random day → find its **best matching unit** (closest node) → move that node and its grid neighbours towards the day. The learning rate falls from 0.5 to 0.01; the neighbourhood shrinks from half the map to 0.5 nodes.
3. **Quality:** quantization error (QE, mean distance day → node) and topographic error (TE, share of days whose 2 closest nodes are not neighbours).

Map size: the rule of thumb 5 × √242 ≈ 78 nodes gives 9 × 9 = 81.

| Map | QE | TE |
| --- | --- | --- |
| 6 × 6 | 0.232 | 0.033 |
| 8 × 8 | 0.208 | 0.033 |
| **9 × 9 (chosen)** | **0.204** | **0.037** |
| 11 × 11 | 0.187 | 0.041 |

## 3.3 From 81 nodes to states: Ward clustering

Ward linkage merges, step by step, the two groups of nodes whose merge adds the least spread. Only **neighbouring** nodes may merge, so each state is one connected area on the map.

| k (states) | 3 | **4** | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- |
| Silhouette of the days | 0.264 | **0.313** | 0.308 | 0.256 | 0.264 |

**k = 4** has the best silhouette; k = 5 only splits the rain state into warm and mild.
**Stability:** with 5 other random seeds, the same days group together again (adjusted Rand index 0.76, minimum 0.70).

## 3.4 The 4 states (medians)

| State | Days | Months | Temp °C | Inflow | NH₄ in | Load kg/d | Peak ratio | Nit. rate | Meaning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | 46 | Sep, Nov, Oct | 15.8 | 217 | 36.1 | 184 | 2.36 | 0.35 | rain events (flow peaks) |
| S1 | 51 | Feb, Jan, Oct | 11.5 | 397 | 23.2 | 183 | 1.25 | 0.30 | cold & wet, diluted inflow |
| S2 | 88 | Dec, Mar, Jan | 12.9 | 151 | 46.4 | 177 | 1.24 | 0.16 | cool & dry, concentrated inflow, slowest nitrification |
| S3 | 57 | Aug, Sep, Oct | 18.7 | 121 | 44.8 | 136 | 1.22 | 0.37 | warm & dry (summer) |

Names come from `name_state()` in `states.py` and must be checked against the figures and with Prof. Kern.

## 3.5 KPIs per state and mode: the key result

Aerated lane-hours per kg NH₄-N removed (lower is better):

| State | Intermittent days | Continuous days |
| --- | --- | --- |
| S0 | 0.153 (41 d) | 0.224 (5 d) |
| S1 | 0.138 (40 d) | 0.278 (11 d) |
| S2 | 0.161 (74 d) | 0.291 (14 d) |
| S3 | 0.220 (57 d) | none |

**Inside the same plant state**, continuous aeration needs about 1.5–2× more aeration time per kg N. NH₄ + NO₃ stays similar (e.g. S2: 5.6 vs 5.7 mg/L). The extra aeration comes from the operating choice, not from the weather.

## 3.6 Suggested setpoints per state

Rule: inside each state, take the intermittent days whose NH₄ 95th percentile is at most 10 % above the state's median; of those, the 25 % with the lowest aeration per kg N are the "best days". Their median settings become the suggestion.

| State | Best days | Mode | DO setpoint now → suggested | Aerated % now → suggested | Lane-h/kg N now → best | Upper-bound saving |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | 6 | intermittent | 2.09 → 1.97 | 58.1 → 47.8 | 0.161 → 0.133 | 17 % |
| S1 | 6 | intermittent | 2.10 → 1.93 | 63.1 → 48.1 | 0.168 → 0.127 | 24 % |
| S2 | 12 | intermittent | 2.14 → 2.01 | 64.8 → 52.6 | 0.181 → 0.141 | 22 % |
| S3 | 10 | intermittent | 2.04 → 1.93 | 51.8 → 45.7 | 0.220 → 0.146 | 34 % |

**Read these honestly:**

- The savings are an **upper bound**: best days are partly lucky days, and 6–12 days per state is little.
- Aeration time is still a stand-in for kWh.
- Effluent limits are not in the rule yet (we only require NH₄ not worse than typical).
- The DO setpoint barely changes. The lever is **how long** to aerate, not the DO level.

## 3.7 Novelty (for the online part)

The distance of a day to its best node is its **novelty**. The limit is 1.2 × the 99th percentile of the training days = **0.58**. Online, a higher value means "condition never seen, or a faulty sensor".

## 3.8 Figures

`fig7` U-matrix, state map, hit map · `fig8` component planes (where each feature is high on the map) · `fig9` state of each day + temperature + continuous days · `fig10` KPI per state and mode.

## 3.9 Next improvements

- Train Aug–Jan, test Feb–Mar (are new days assigned sensibly?).
- 6-hour windows; per-lane states.
- Effluent limits in the best-days rule; real kWh.
