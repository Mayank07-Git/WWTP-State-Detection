# Project notes – methods, results and open questions

One document for the whole method, step by step. Code file per step:

| Step | Code |
| --- | --- |
| 1 Data: merge both deliveries, cleaning flags | `src/data.py` |
| 2 KPIs (aeration time; A–G with real air flow) | `src/kpis.py` |
| 3 Features: cycles + daily table (SOM); 3 h windows (PCA, ML) | `src/features.py` |
| 4 Exploration: correlation, PCA, t-SNE | `src/pca_tsne.py` |
| 5 SOM baseline (Kern et al. 2011): 4 states, KPIs and setpoints per state | `src/states.py` |
| 6 Online: OPC UA replay server, state client, web dashboard | `src/opcua_server.py`, `src/state_client.py`, `src/dashboard.py` |
| Figures for report / slides | `src/figures.py` |
| Run everything + reference checks | `src/pipeline.py` |

The sections below were written step by step during the project (Oct–Dec 2026).


## Step 1: Cleaning, data-quality flags and KPIs

**Goal:** turn the raw plant export into one trusted 1-minute dataset, with a reason for every removed value, and compute the first energy KPIs.

| | |
| --- | --- |
| Input | `data/raw.csv` (Gesamtdaten_Klaerwerk_2025_08_bis_2026_03.csv, 349,869 rows) |
| Code | `src/data.py`, `src/kpis.py`, `src/figures.py` |
| Run | `python src/data.py` → `python src/kpis.py` → `python src/figures.py` (or all: `python src/pipeline.py`) |
| Output | `outputs/clean_1min.csv.gz`, `outputs/flags_1min.csv.gz`, `outputs/kpi_daily.csv`, `outputs/kpi_monthly.csv`, `outputs/fig1`–`fig6` |

### 1.1 The data

1-minute values, 1 Aug 2025 to 1 Apr 2026 (UTC), inflow + two aeration lanes (BL1, BL2).

| Column | Meaning | Unit | Role |
| --- | --- | --- | --- |
| `zulauf_menge` | inflow | **to confirm** (m³/h assumed) | input |
| `zulauf_nh4` | inflow ammonium NH₄-N | mg/L | input |
| `blX_phase_soll` | phase command: 1 = air on (nitrification), 2 = air off (denitrification) | – | manipulated |
| `blX_o2` / `blX_o2_soll` | dissolved oxygen / its setpoint | mg/L | controlled / setpoint |
| `blX_nh4nitri`, `blX_no3nitri` | tank ammonium / nitrate | mg/L | result |
| `blX_temp` | water temperature | °C | input |

Operation: **intermittent aeration** (≈ 50 min air on, ≈ 40 min air off per lane), with an ammonium-dependent DO setpoint.

### 1.2 What `data.py` does, in order

1. **Read** the CSV, parse timestamps as UTC.
2. **Drop duplicate timestamps.** Each monthly export repeats its first minute: 7 duplicates.
3. **Re-index to a regular 1-minute grid.** Missing rows (29.03.2026 23:00 → 30.03.2026 00:19) become empty: 59 values per signal flagged `missing`.
4. **`apply_rules()`**, the cleaning rules. This same function is reused online by the OPC UA state client:

| Flag | Rule | Why |
| --- | --- | --- |
| `logging_outage` | 15.08.2025 20:43 → 16.08.2025 09:58: all signals frozen | data logger outage, values were forward-filled |
| `out_of_range` | outside `LIMITS` (e.g. NO₃ < 0.05, temperature < 2 °C, DO > 6) | physically impossible, e.g. temperature 0.0 during probe cleaning |
| `frozen` | no change for ≥ `FROZEN_MIN` minutes (inflow NH₄ 4 h, temperature 48 h, flow and DO 4 h) | the export has **no empty cells**: gaps were filled with the last value, so frozen = missing |
| `at_floor` | tank NH₄ ≤ 0.1 for ≥ 60 min | **kept**: real value "0.1 or less", the analyzer cannot read lower |
| `ok` | passed all checks | |

5. Bad values are set to empty in `clean_1min`. **Nothing is deleted**: `flags_1min` says why for every value.

DO = 0 for a long time is **not** flagged as frozen: it is real (no aeration in phase 2).

### 1.3 KPIs (`kpis.py`)

There is **no blower power or air flow** in the data. Until it arrives, **aerated lane-hours replace kWh** (blowers run when the phase is 1). When energy data arrives, replace `aer_h` by kWh: the formulas stay the same.

| KPI | Formula per day | Better |
| --- | --- | --- |
| Specific aeration energy (main) | aerated lane-hours ÷ kg NH₄-N removed (later: kWh ÷ kg) | lower |
| NH₄-N load in | Σ flow × NH₄ in | – |
| NH₄-N removed | Σ flow × (NH₄ in − NH₄ tank) | – |
| Aeration share | % of time in phase 1 | – |
| Over-aeration | % of aerated time with tank NH₄ ≤ 0.3 mg/L | lower |
| Effluent NH₄, NO₃, NH₄ + NO₃ | tank values | lower |

`FLOW_TO_M3H = 1.0` in `kpis.py` and `features.py`: set 3.6 if the flow unit turns out to be L/s. Ratios between days and states do not change.

### 1.4 Reference numbers: your run must match these

Flags per signal (`data.py` output):

| Signal | ok | out_of_range | frozen | at_floor |
| --- | --- | --- | --- | --- |
| zulauf_nh4 | 345,063 | 162 | 3,841 | 0 |
| bl1_no3nitri | 341,938 | 7,128 | 0 | 0 |
| bl1_nh4nitri | 292,337 | 0 | 0 | 56,729 |
| bl1_temp | 343,972 | 86 | 5,008 | 0 |
| bl2_no3nitri | 344,535 | 4,531 | 0 | 0 |

Every signal: 796 `logging_outage`, 59 `missing`.

Monthly KPIs (`kpis.py` output):

| Month | Temp °C | Load kg N/d | Aerated % | Lane-h per kg N | Over-aeration % |
| --- | --- | --- | --- | --- | --- |
| Aug 25 | 19.7 | 132 | 57.1 | 0.22 | 1.1 |
| Oct 25 | 16.5 | 165 | 46.5 | 0.14 | 19.6 |
| Dec 25 | 13.4 | 186 | 54.7 | 0.15 | 12.5 |
| Jan 26 | 11.3 | 189 | 75.9 | 0.21 | 48.5 |
| Mar 26 | 12.6 | 188 | 75.2 | 0.20 | 46.1 |

### 1.5 Findings from this step

1. **Continuous aeration** on 29 days (all Jan–Mar 2026, up to 13 days in a row): ≈ 70 % more aeration time per kg NH₄-N than normal winter days, with about the same NH₄ + NO₃ in the tank.
2. **DO often does not reach its setpoint** in aerated phases (plateau at 0.6–0.8 mg/L, 21–90 % of phases depending on month and lane). The blowers probably run at their limit.

### 1.6 Known limits / open questions

- Flow unit not confirmed. No energy data. Flow split between lanes assumed 50/50.
- Tank values are used as "effluent"; real effluent after the clarifier is missing.
- `LIMITS` and `FROZEN_MIN` were chosen by inspection: review them when a new dataset arrives.

---

## Step 2: Cycle table and daily features

**Goal:** turn 1-minute values into one row per day that describes the **plant condition** (input for the SOM), plus a second group of numbers that describes **what the control did and what it cost** (not in the SOM).

| | |
| --- | --- |
| Input | cleaned data from Step 1 (`load()` in `data.py`) |
| Code | `src/features.py` |
| Run | `python src/features.py` |
| Output | `outputs/cycles.csv` (one row per aeration phase), `outputs/features_daily.csv` (one row per day) |

### 2.1 Why not cluster the 1-minute values directly?

One air-on/air-off cycle takes ≈ 90 minutes. Clustering raw minutes would mainly find "air on" vs "air off", which we already know from the phase signal. Biological states change over **days**, so we describe each day.

### 2.2 The cycle table

`phase_episodes()` cuts each lane's phase signal into episodes. Episodes shorter than 20 min or longer than 180 min (continuous aeration) are skipped. For each episode:

| Column | Meaning |
| --- | --- |
| `lane`, `start`, `phase`, `minutes` | which lane, when, air on (1) or off (2), how long |
| `nh4_start`, `no3_start` | mean of the first 5 minutes |
| `do_max`, `do_sp` | highest DO reached, mean setpoint |
| `nit_rate` | air-on phases with NH₄ start ≥ 0.4 mg/L: **how fast NH₄ falls** [mg/L per h] (minus the slope of a straight-line fit) |
| `deni_rate` | air-off phases with NO₃ start ≥ 1.0 mg/L: **how fast NO₃ falls** [mg/L per h] |

These rates are **net**: removal by bacteria minus new inflow. A single cycle is noisy, so we use the **daily median**.

### 2.3 The daily feature table: two groups

`window_features(x, cycles)` computes one row for **any** time window. Offline it gets one calendar day; online the state client gives it the last 24 hours. Same code = same numbers.

| Group | Feature | Meaning |
| --- | --- | --- |
| **A: plant condition (SOM input)** | `temp` | mean water temperature |
| | `inflow` | mean inflow |
| | `nh4_in` | mean inflow ammonium |
| | `load_in` | NH₄-N load in, kg/day |
| | `peak_ratio` | 95th percentile ÷ median flow: rain and storm sign |
| | `nit_rate`, `deni_rate` | daily median of the cycle rates: **biological activity** |
| **B: operation and result (not in SOM)** | `aer_share`, `continuous` | % aerated; 1 if > 95 % |
| | `do_sp`, `do_plateau` | mean DO setpoint; % of air-on phases where DO stayed > 0.5 below setpoint |
| | `nh4_out`, `nh4_out_p95`, `no3_out`, `tin_out` | tank results |
| | `aer_h_per_kgN`, `over_aer` | energy KPIs from Step 1 |

**Why the split matters:** if control actions (aeration share, continuous mode) went into the SOM, it would mainly learn the operator's mode. With the split we can say: *"in the same plant state, continuous days used X % more aeration per kg N than intermittent days"*. That is the argument for state-based control.

**Rules:**

- Days with < 80 % flow data are skipped.
- On continuous-aeration days there are no cycles, so no rates. They are filled from neighbouring days (biology changes slowly), and marked in `nit_rate_filled` / `deni_rate_filled`.

### 2.4 Reference numbers

| Check | Value |
| --- | --- |
| Cycles | 12,623 (6,298 air-on, 6,325 air-off) |
| Cycles with a nitrification rate / denitrification rate | 5,844 / 6,205 |
| Median nit_rate / deni_rate | 0.28 / 0.81 mg/L per h |
| Days in feature table | 243 (rates filled on 30 days) |
| Mean temp / inflow / load_in | 14.7 °C / 214.7 / 170.2 kg N/d |

Strongest correlations between SOM features: inflow ↔ inflow NH₄ −0.82 (rain dilutes), temperature ↔ load −0.57, temperature ↔ nitrification rate +0.43 (warm bacteria work faster).

### 2.5 Known limits

- Net rates depend on the inflow during the phase; a load-corrected rate would be cleaner.
- Daily windows hide day/night patterns. Testing 6-hour windows is a next step.
- Both lanes are averaged; per-lane states may be needed if the lanes behave differently.

---

## Step 3: SOM, 4 plant states, KPIs and suggested setpoints per state

**Goal:** group the days into a few plant states with a Self-Organizing Map (method of Kern et al. 2011), then measure energy per state and derive a setpoint suggestion per state.

| | |
| --- | --- |
| Input | `outputs/features_daily.csv` (group A features) |
| Code | `src/states.py` (algorithm), `src/states.py` (this step) |
| Run | `python src/states.py` |
| Output | `outputs/som_model.json` (**used online**), `day_states.csv`, `state_profile.csv`, `state_kpis.csv`, `state_setpoints.csv`, `fig7`–`fig10` |

### 3.1 Preparing the input

1. The 7 group-A features of 242 days.
2. `inflow` and `peak_ratio` → log, because rain days are extreme.
3. Scale each feature to 0–1 between its 1st and 99th percentile (robust min-max, as in Kern et al.). Without scaling, inflow (~200) would dominate the nitrification rate (~0.3).

### 3.2 The SOM (`states.py`)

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

### 3.3 From 81 nodes to states: Ward clustering

Ward linkage merges, step by step, the two groups of nodes whose merge adds the least spread. Only **neighbouring** nodes may merge, so each state is one connected area on the map.

| k (states) | 3 | **4** | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- |
| Silhouette of the days | 0.264 | **0.313** | 0.308 | 0.256 | 0.264 |

**k = 4** has the best silhouette; k = 5 only splits the rain state into warm and mild.
**Stability:** with 5 other random seeds, the same days group together again (adjusted Rand index 0.76, minimum 0.70).

### 3.4 The 4 states (medians)

| State | Days | Months | Temp °C | Inflow | NH₄ in | Load kg/d | Peak ratio | Nit. rate | Meaning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | 46 | Sep, Nov, Oct | 15.8 | 217 | 36.1 | 184 | 2.36 | 0.35 | rain events (flow peaks) |
| S1 | 51 | Feb, Jan, Oct | 11.5 | 397 | 23.2 | 183 | 1.25 | 0.30 | cold & wet, diluted inflow |
| S2 | 88 | Dec, Mar, Jan | 12.9 | 151 | 46.4 | 177 | 1.24 | 0.16 | cool & dry, concentrated inflow, slowest nitrification |
| S3 | 57 | Aug, Sep, Oct | 18.7 | 121 | 44.8 | 136 | 1.22 | 0.37 | warm & dry (summer) |

Names come from `name_state()` in `states.py` and must be checked against the figures and with Prof. Kern.

### 3.5 KPIs per state and mode: the key result

Aerated lane-hours per kg NH₄-N removed (lower is better):

| State | Intermittent days | Continuous days |
| --- | --- | --- |
| S0 | 0.153 (41 d) | 0.224 (5 d) |
| S1 | 0.138 (40 d) | 0.278 (11 d) |
| S2 | 0.161 (74 d) | 0.291 (14 d) |
| S3 | 0.220 (57 d) | none |

**Inside the same plant state**, continuous aeration needs about 1.5–2× more aeration time per kg N. NH₄ + NO₃ stays similar (e.g. S2: 5.6 vs 5.7 mg/L). The extra aeration comes from the operating choice, not from the weather.

### 3.6 Suggested setpoints per state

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

### 3.7 Novelty (for the online part)

The distance of a day to its best node is its **novelty**. The limit is 1.2 × the 99th percentile of the training days = **0.58**. Online, a higher value means "condition never seen, or a faulty sensor".

### 3.8 Figures

`fig7` U-matrix, state map, hit map · `fig8` component planes (where each feature is high on the map) · `fig9` state of each day + temperature + continuous days · `fig10` KPI per state and mode.

### 3.9 Next improvements

- Train Aug–Jan, test Feb–Mar (are new days assigned sensibly?).
- 6-hour windows; per-lane states.
- Effluent limits in the best-days rule; real kWh.

---

## Step 4: OPC UA replay server, state client and web dashboard

**Goal:** run the trained model **live**: plant values arrive over OPC UA, the plant state is computed every simulated hour, and state + suggested setpoints are shown on a dashboard and published back over OPC UA.

| | |
| --- | --- |
| Input | `data/raw.csv` (replayed), `outputs/som_model.json` (from Step 3) |
| Code | `src/opcua_server.py`, `src/state_client.py`, `src/dashboard.py`, `src/opcua_server.py` (`src/dashboard.py` = desktop window, laptop only) |
| Run (Docker) | `docker compose up` → http://localhost:8501 |
| Run (laptop) | 3 terminals: `python src/opcua_server.py` · `python src/state_client.py` · `streamlit run src/dashboard.py` |
| Output | live dashboard, `StateEngine` OPC UA tags, `outputs/live_states.csv` |

### 4.1 Architecture

```
opcua_server.py ── 14 plant tags ──► state_client.py ── writes result ──► opcua_server.py
(replays the CSV,                    (24 h buffer → clean → features      (StateEngine/ folder)
 stands in for the plant)             → SOM → state, every sim. hour)           │
                                                                                ▼
                                                                  dashboard.py / UaExpert / SCADA
```

The state engine **only gives advice. It never writes to the plant tags.**

### 4.2 OPC UA address space (`opc.tcp://localhost:4840/kerncs/`, namespace `urn:kerncs:wwtp`)

| Folder | Variable | Type | Written by |
| --- | --- | --- | --- |
| `Plant` | `SimTime` + the 14 CSV columns (`zulauf_nh4`, `bl1_o2`, ...) | String / Double | replay server (read-only for clients) |
| `Plant` | `Row` = [minutes since 1970, the 14 tags] | Double array | replay server: one complete value per minute, for subscriptions |
| `StateEngine` | `State` (−1 = unknown), `StateName`, `Node`, `Novelty`, `Unknown` | Int32 / String / Double / Boolean | state client |
| | `SuggestedMode`, `SuggestedDoSp`, `SuggestedAerShare` | String / Double | state client |
| | `ActualDoSp24h`, `ActualAerShare24h`, `LastUpdate`, `DataCoverage24h` | Double / String | state client |

`SimTime` is written last in each minute, so a client that sees a new `SimTime` knows the row is complete.

### 4.3 The replay server

- Reads the CSV and writes one row per simulated minute.
- `REPLAY_SPEED` = simulated minutes per real second (10 → one plant day in 2.4 minutes).
- `REPLAY_START` = first replayed day. Use 2026-01-14 to watch the switch to continuous aeration on 15 Jan.
- Settings are environment variables (in `docker-compose.yml`) or `--speed` / `--start` arguments.

### 4.4 The state client

1. Connects to `OPCUA_URL` and retries for ~2 min if the server is not up yet.
2. Waits until `outputs/som_model.json` exists.
3. **Subscribes** to `Plant/Row`. The server queues every new minute (queue size 100,000), so **no minute is lost**, even while the client is busy computing a state.
4. Keeps a **true 24-hour window**: rows older than 24 h are dropped by timestamp, not by count.
5. After 12 simulated hours, and then every simulated hour:
    - **Coverage check:** % of minutes in the window that arrived. Below 80 % → no state, the dashboard shows "not enough data".
    - Same code as offline: `apply_rules()` → `cycle_table()` + `window_features()` → scale → SOM best node → state, novelty > 0.58 → `Unknown`, suggested setpoints.
    - Writes everything (incl. `DataCoverage24h`) to `StateEngine`, logs to `outputs/live_states.csv` (with coverage and missed minutes).
6. No cycles in the window (continuous aeration) → the last known rates are used.

**Bug fixed on 18 Nov 2026:** the first version **polled** `SimTime` and read the tags. On a slow laptop at speed 10 it missed many minutes. It also kept the last 1,440 *rows* instead of the last 24 *hours*. So its window covered ~2 days with half the minutes empty, and empty minutes counted as "air off": a 100 % continuous day (e.g. 15 Mar 2026) showed as ~50 % "intermittent". Fixed by subscription, a time-based window, the coverage check, and counting aerated time only over minutes that have data. Tested at speed 60: 0 minutes missed, 13–15 Mar correctly shown as 100 % aerated.

### 4.5 The web dashboard

An ordinary OPC UA client (like a SCADA screen), refreshed every 2 s:

- SOM state map with the current position (ring) and the last 24 hours (line)
- current state name, node, novelty; red warning if unknown
- table: aeration mode, DO setpoint, aerated time, **now (last 24 h) vs suggested for this state**
- warning when the plant runs a different mode than the best past days
- trend of the last 2 days: NH₄, DO, DO setpoint (lane 1)

### 4.6 Reference behaviour (replay from 2026-01-14)

- The first state appears after 12 simulated hours: S1 "cold & wet, diluted inflow", novelty ≈ 0.2.
- From 15 Jan ~10:00 UTC the plant switches to continuous aeration. Aerated time in the last 24 h climbs to ~99 %. The mode shows "partly continuous", then "continuous", while the suggestion stays "intermittent, ~48 %".
- No `Unknown` during January.

### 4.7 Checking with UaExpert (optional)

Install UaExpert (free, Unified Automation) → *Add server* → custom URL `opc.tcp://localhost:4840/kerncs/` → *None* security → browse `Objects/Plant` and `Objects/StateEngine`, and drag variables into the data view.

### 4.8 Security note (demo vs real plant)

The demo server has no encryption and no login: fine on a laptop only. A real plant connection must be:

- **read-only** for plant tags
- **Basic256Sha256** with certificates, and a user account
- ideally through a DMZ / OPC UA aggregation server, never directly into the control network

The state engine should publish only into its own namespace.

---

## Step 5: Autoencoder vs SOM, a fair comparison

**Question:** would an autoencoder find better plant states than the SOM?
**Answer on this dataset:** no. Autoencoder + k-means gives the least clear and least stable states. The SOM stays, and the key energy finding holds whichever method is used.

| | |
| --- | --- |
| Input | `outputs/day_states.csv` (242 days, 7 group-A features), scaling from `outputs/som_model.json` |
| Code | `src/compare_autoencoder.py (removed in the Dec 2026 clean-up, still in the Git history)` (uses scikit-learn) |
| Run | `python src/compare_autoencoder.py (removed in the Dec 2026 clean-up, still in the Git history)` · Docker: `docker compose run --rm pipeline python src/compare_autoencoder.py (removed in the Dec 2026 clean-up, still in the Git history)` |
| Output | `ae_comparison.csv`, `ae_comparison_per_seed.csv`, `ae_day_scores.csv`, `fig13_ae_latent.png`, `fig14_ae_anomaly.png` |

### 5.1 What an autoencoder is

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

### 5.2 Three methods, same data, k = 4 states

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

### 5.3 Do the autoencoder clusters make process sense?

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

### 5.4 The key energy finding holds with every method

Aerated lane-hours per kg NH₄-N, autoencoder clusters:

| AE cluster | Intermittent days | Continuous days |
| --- | --- | --- |
| 0 | 0.165 (98 d) | 0.292 (19 d) |
| 1 | 0.159 (24 d) | 0.258 (2 d) |
| 3 | 0.139 (66 d) | 0.242 (9 d) |

As with the SOM states: **in the same conditions, continuous aeration needs ~1.6–1.8× more aeration per kg N.** This is the strongest result of the project, and it does not depend on the clustering method.

### 5.5 Anomaly score: reconstruction error vs SOM novelty

- Rank correlation **0.72**: both mostly agree which days are unusual.
- **Autoencoder top days:** 23 Oct, 9 Sep, 27 Oct, 10 Nov 2025, 10 Feb 2026. All are **real rain or high-flow days** (inflow up to 615, flow peaks), not sensor faults.
- **SOM top day: 2 Aug 2025**, novelty 0.78, above the 0.58 limit. That is the day with the frozen inflow-NH₄ analyzer and the nitrate analyzer at 0 (see Step 1). The autoencoder ranks it only 34th of 242.
- Limit of this test: the worst sensor faults are already removed by cleaning, and days with < 80 % data are skipped. So a daily autoencoder cannot show what it would do on raw faulty data.

### 5.6 Conclusion and where an autoencoder still makes sense

**Keep SOM + Ward for the states.** It gives a map, a path and novelty that are easy to explain, and it is the supervisor's method. Report k-means as the baseline that confirms the states.

An autoencoder is worth trying where there is much more data:

1. **Sensor-fault detection on raw hourly or minute data** (≈ 350,000 minutes), checked against the known faults in Step 1.
2. **Early peak-load detection** with an LSTM autoencoder on inflow sequences t…t-40 (the poster's goal).

---

## 06 – Second data delivery (Nov 2026) and KPIs with real air flow

### What the professor sent
- `wiski_anonym.zip`: 43 CSV files, one per month and part: `BL1` (lane 1), `BL2` (lane 2), `GBL` (air valves)
- Period: 1 Aug 2025 – 30 Sep 2026 (14 months, 1-minute values)

### What we checked
- **Same plant, same sensors:** for Aug 2025 – Mar 2026, all 12 lane signals are 100 % identical to the first delivery → safe to merge
- **New signals:** air flow per lane (`Luftmenge`, probably Nm³/h, max ~2700) and 5 valve positions
- **Missing:** inflow (`zulauf_menge`) and inflow NH4 (`zulauf_nh4`) exist only in the first delivery → only until 31 Mar 2026
- **Data problems:** 13 duplicate timestamps (month files overlap), 2 gaps of about 1 h (29 Mar 2026 = clock change, 14 Sep 2026), phase value 0 in 57 rows, valve values > 100 % in about 120 rows (set to empty)
- **Valves:** 1V01 + 1V02 belong to lane 1, 1V03 + 1V04 to lane 2, 1V05 is almost always closed

### Merge
`python src/data.py` → `outputs/merged_1min.csv.gz` (new 14 months + old inflow columns, our column names + `bl1_air`, `bl2_air`, `valve_1v01..05`). The script stops if the two deliveries ever disagree.

### KPI scenario A – ammonium (professor's example)
**Air per kg NH4-N removed = air volume [Nm³] / NH4-N removed [kg]**, removed = inflow × (NH4 in − NH4 out). Only Aug 2025 – Mar 2026, because it needs inflow.
- Monthly: 370 – 450 Nm³/kg
- **Jan–Mar 2026, same temperature (~11.8 °C) and same load (~180 kg/day):**
  - intermittent days: 399 Nm³/kg, NH4 out 0.9 mg/l
  - continuous days: 468 Nm³/kg (+17 %), NH4 out 0.1 mg/l
  - → continuous aeration costs about +8,500 Nm³ air per day for an NH4 value that is already far below the limit

### KPI scenario B – over-aeration (our second scenario)
**Share of air blown while lane NH4 ≤ 0.3 mg/l** (the ammonium is already gone, so this air does almost nothing). All 14 months, no inflow needed.
- Intermittent lane-days: 2–3 % of the air; continuous lane-days: practically 100 %
- Jan 2026: 47 % of all air; Mar 2026: 43 %; summer 2026: 0–15 %
- Continuous days by month: Jan 26, Feb 14, Mar 18, Apr 14, May 16, Jun 6, Jul 10 lane-days → **not only a winter issue**
- Extra: blower at limit (air ≥ 2650 Nm³/h) in 30–90 % of aerated minutes → blowers often run flat out


### Extra KPIs (all 14 months, no inflow needed) – `python src/kpis.py`
**C – Nitrogen trade-off: TIN = NH4 + NO3 in the lane**
- Continuous lane-days: NH4 lower, but NO3 higher (no denitrification phase) → TIN 6.07 vs 5.57 mg/l
- Jan–Mar only: TIN 5.50 (continuous) vs 5.25 (intermittent)
- → continuous aeration uses MORE air and gives slightly WORSE total nitrogen

**D – DO control quality: O2 more than 0.5 mg/l below its setpoint (% of aerated minutes)**
- 35–96 % per month; median O2 in aeration only 0.7–1.0 mg/l, setpoint 1.8–2.5 mg/l
- 80–86 % of these minutes happen with the blower at its limit → the setpoint is often physically impossible
- NH4 is still removed with ~1 mg/l O2 → question: is a 2.0–2.5 mg/l setpoint necessary? (energy-saving idea, not proven)

**E – Air per mg/l NH4 drop, per intermittent aeration phase** (2,841 phases)
- Median 5,331 Nm³ per mg/l; Aug 2025: 3,812 → Aug 2026: 5,322 at the same temperature (+40 %)
- Possible causes: higher load during the phase, sludge change, diffuser fouling → ask the professor
- Caution: inflow during the phase is not included (no inflow data after March)

**F – Throttling: blower at limit while valves are not at their upper stop**
- Almost 0 % → no throttling waste. When the blowers run flat out the valves are already at their stop
  (valves never go above ~44 % / ~28 %) → the aeration system is at its capacity limit

**G – Lane balance: air lane 2 / lane 1** = 1.02–1.26 → lane 2 always needs more air (from Jun 2026 about +25 %)

### Open questions for the professor
1. Inflow + inflow NH4 for Apr–Sep 2026? (needed for scenario A and for the SOM states, which use inflow features)
2. Units: air in Nm³/h? Inflow in m³/h?
3. Why does the plant switch to continuous aeration (manual, rule, rain, sensor fault)?
4. June 2026: lane NH4 never goes below 0.4 mg/l (other months 0.1). Sensor offset or calibration?
5. Why does lane 2 need up to 25 % more air than lane 1 (load split, diffusers)?
6. Air per mg/l NH4 is +40 % in Aug 2026 vs Aug 2025: diffuser cleaning / sludge change known?
7. Effluent limit for NH4-N (8 mg/l at T > 12 °C?) → decides how much over-aeration is really "waste"

### Files
`src/data.py`, `src/kpis.py`, `src/kpis.py`, `src/figures.py` → `outputs/kpi_air_*.csv`, `outputs/kpi_extra_*.csv`, `outputs/fig_air_kpis.png`, `outputs/fig_extra_kpis.png`

Run all at once: `python src/pipeline.py`, or in Docker: `docker compose run --rm pipeline`
