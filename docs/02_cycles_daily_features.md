# Step 2: Cycle table and daily features

**Goal:** turn 1-minute values into one row per day that describes the **plant condition** (input for the SOM), plus a second group of numbers that describes **what the control did and what it cost** (not in the SOM).

| | |
| --- | --- |
| Input | cleaned data from Step 1 (`load()` in `load_data.py`) |
| Code | `src/features.py` |
| Run | `python src/features.py` |
| Output | `outputs/cycles.csv` (one row per aeration phase), `outputs/features_daily.csv` (one row per day) |

## 2.1 Why not cluster the 1-minute values directly?

One air-on/air-off cycle takes ≈ 90 minutes. Clustering raw minutes would mainly find "air on" vs "air off", which we already know from the phase signal. Biological states change over **days**, so we describe each day.

## 2.2 The cycle table

`phase_episodes()` cuts each lane's phase signal into episodes. Episodes shorter than 20 min or longer than 180 min (continuous aeration) are skipped. For each episode:

| Column | Meaning |
| --- | --- |
| `lane`, `start`, `phase`, `minutes` | which lane, when, air on (1) or off (2), how long |
| `nh4_start`, `no3_start` | mean of the first 5 minutes |
| `do_max`, `do_sp` | highest DO reached, mean setpoint |
| `nit_rate` | air-on phases with NH₄ start ≥ 0.4 mg/L: **how fast NH₄ falls** [mg/L per h] (minus the slope of a straight-line fit) |
| `deni_rate` | air-off phases with NO₃ start ≥ 1.0 mg/L: **how fast NO₃ falls** [mg/L per h] |

These rates are **net**: removal by bacteria minus new inflow. A single cycle is noisy, so we use the **daily median**.

## 2.3 The daily feature table: two groups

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

## 2.4 Reference numbers

| Check | Value |
| --- | --- |
| Cycles | 12,623 (6,298 air-on, 6,325 air-off) |
| Cycles with a nitrification rate / denitrification rate | 5,844 / 6,205 |
| Median nit_rate / deni_rate | 0.28 / 0.81 mg/L per h |
| Days in feature table | 243 (rates filled on 30 days) |
| Mean temp / inflow / load_in | 14.7 °C / 214.7 / 170.2 kg N/d |

Strongest correlations between SOM features: inflow ↔ inflow NH₄ −0.82 (rain dilutes), temperature ↔ load −0.57, temperature ↔ nitrification rate +0.43 (warm bacteria work faster).

## 2.5 Known limits

- Net rates depend on the inflow during the phase; a load-corrected rate would be cleaner.
- Daily windows hide day/night patterns. Testing 6-hour windows is a next step.
- Both lanes are averaged; per-lane states may be needed if the lanes behave differently.
