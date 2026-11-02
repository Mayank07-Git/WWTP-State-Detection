# Step 1: Cleaning, data-quality flags and KPIs

**Goal:** turn the raw plant export into one trusted 1-minute dataset, with a reason for every removed value, and compute the first energy KPIs.

| | |
| --- | --- |
| Input | `data/raw.csv` (Gesamtdaten_Klaerwerk_2025_08_bis_2026_03.csv, 349,869 rows) |
| Code | `src/load_data.py`, `src/kpis.py`, `src/figures.py` |
| Run | `python src/load_data.py` → `python src/kpis.py` → `python src/figures.py` (or all: `python src/pipeline.py`) |
| Output | `outputs/clean_1min.csv.gz`, `outputs/flags_1min.csv.gz`, `outputs/kpi_daily.csv`, `outputs/kpi_monthly.csv`, `outputs/fig1`–`fig6` |

## 1.1 The data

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

## 1.2 What `load_data.py` does, in order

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

## 1.3 KPIs (`kpis.py`)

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

## 1.4 Reference numbers: your run must match these

Flags per signal (`load_data.py` output):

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

## 1.5 Findings from this step

1. **Continuous aeration** on 29 days (all Jan–Mar 2026, up to 13 days in a row): ≈ 70 % more aeration time per kg NH₄-N than normal winter days, with about the same NH₄ + NO₃ in the tank.
2. **DO often does not reach its setpoint** in aerated phases (plateau at 0.6–0.8 mg/L, 21–90 % of phases depending on month and lane). The blowers probably run at their limit.

## 1.6 Known limits / open questions

- Flow unit not confirmed. No energy data. Flow split between lanes assumed 50/50.
- Tank values are used as "effluent"; real effluent after the clarifier is missing.
- `LIMITS` and `FROZEN_MIN` were chosen by inspection: review them when a new dataset arrives.
