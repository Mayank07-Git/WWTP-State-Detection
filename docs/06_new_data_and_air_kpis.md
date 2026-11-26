# 06 – Second data delivery (Nov 2026) and KPIs with real air flow

## What the professor sent
- `wiski_anonym.zip`: 43 CSV files, one per month and part: `BL1` (lane 1), `BL2` (lane 2), `GBL` (air valves)
- Period: 1 Aug 2025 – 30 Sep 2026 (14 months, 1-minute values)

## What we checked
- **Same plant, same sensors:** for Aug 2025 – Mar 2026, all 12 lane signals are 100 % identical to the first delivery → safe to merge
- **New signals:** air flow per lane (`Luftmenge`, probably Nm³/h, max ~2700) and 5 valve positions
- **Missing:** inflow (`zulauf_menge`) and inflow NH4 (`zulauf_nh4`) exist only in the first delivery → only until 31 Mar 2026
- **Data problems:** 13 duplicate timestamps (month files overlap), 2 gaps of about 1 h (29 Mar 2026 = clock change, 14 Sep 2026), phase value 0 in 57 rows, valve values > 100 % in about 120 rows (set to empty)
- **Valves:** 1V01 + 1V02 belong to lane 1, 1V03 + 1V04 to lane 2, 1V05 is almost always closed

## Merge
`python src/merge_data.py` → `outputs/merged_1min.csv.gz` (new 14 months + old inflow columns, our column names + `bl1_air`, `bl2_air`, `valve_1v01..05`). The script stops if the two deliveries ever disagree.

## KPI scenario A – ammonium (professor's example)
**Air per kg NH4-N removed = air volume [Nm³] / NH4-N removed [kg]**, removed = inflow × (NH4 in − NH4 out). Only Aug 2025 – Mar 2026, because it needs inflow.
- Monthly: 370 – 450 Nm³/kg
- **Jan–Mar 2026, same temperature (~11.8 °C) and same load (~180 kg/day):**
  - intermittent days: 399 Nm³/kg, NH4 out 0.9 mg/l
  - continuous days: 468 Nm³/kg (+17 %), NH4 out 0.1 mg/l
  - → continuous aeration costs about +8,500 Nm³ air per day for an NH4 value that is already far below the limit

## KPI scenario B – over-aeration (our second scenario)
**Share of air blown while lane NH4 ≤ 0.3 mg/l** (the ammonium is already gone, so this air does almost nothing). All 14 months, no inflow needed.
- Intermittent lane-days: 2–3 % of the air; continuous lane-days: practically 100 %
- Jan 2026: 47 % of all air; Mar 2026: 43 %; summer 2026: 0–15 %
- Continuous days by month: Jan 26, Feb 14, Mar 18, Apr 14, May 16, Jun 6, Jul 10 lane-days → **not only a winter issue**
- Extra: blower at limit (air ≥ 2650 Nm³/h) in 30–90 % of aerated minutes → blowers often run flat out


## Extra KPIs (all 14 months, no inflow needed) – `python src/kpis_extra.py`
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

## Open questions for the professor
1. Inflow + inflow NH4 for Apr–Sep 2026? (needed for scenario A and for the SOM states, which use inflow features)
2. Units: air in Nm³/h? Inflow in m³/h?
3. Why does the plant switch to continuous aeration (manual, rule, rain, sensor fault)?
4. June 2026: lane NH4 never goes below 0.4 mg/l (other months 0.1). Sensor offset or calibration?
5. Why does lane 2 need up to 25 % more air than lane 1 (load split, diffusers)?
6. Air per mg/l NH4 is +40 % in Aug 2026 vs Aug 2025: diffuser cleaning / sludge change known?
7. Effluent limit for NH4-N (8 mg/l at T > 12 °C?) → decides how much over-aeration is really "waste"

## Files
`src/merge_data.py`, `src/kpis_air.py`, `src/kpis_extra.py`, `src/figures_air.py` → `outputs/kpi_air_*.csv`, `outputs/kpi_extra_*.csv`, `outputs/fig_air_kpis.png`, `outputs/fig_extra_kpis.png`

Run all at once: `python src/pipeline_air.py`, or in Docker: `docker compose run --rm air-kpis`
