"""
Checks that your pipeline run gives the reference results for the first dataset
(Gesamtdaten_Klaerwerk_2025_08_bis_2026_03.csv). Run after the pipeline:

    python src/check_results.py          (Docker: docker compose run --rm pipeline python src/check_results.py)

Every line should say OK. A FAIL means the code, the data file or a library version differs.
When the team changes a rule ON PURPOSE, update the reference value here in the same commit.
"""
import json
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs"
fails = 0


def check(name, got, ref, tol=0.0):
    global fails
    ok = abs(got - ref) <= tol if isinstance(ref, (int, float)) else got == ref
    fails += not ok
    print(f"{'OK  ' if ok else 'FAIL'}  {name:<48} got {got!s:<10} reference {ref}")


# Step 1: cleaning flags and KPIs
f = pd.read_csv(OUT / "flags_1min.csv.gz", index_col=0)
check("rows on 1-min grid", len(f), 349921)
check("bl1_no3nitri out_of_range", int((f.bl1_no3nitri == "out_of_range").sum()), 7128)
check("zulauf_nh4 frozen", int((f.zulauf_nh4 == "frozen").sum()), 3841)
check("bl1_nh4nitri at_floor", int((f.bl1_nh4nitri == "at_floor").sum()), 56729)
m = pd.read_csv(OUT / "kpi_monthly.csv", index_col=0)
check("Jan 2026 aeration share %", round(m.loc["2026-01-01", "aer_share_%"], 2), 75.88, 0.01)
check("Oct 2025 lane-h per kg N", round(m.loc["2025-10-01", "aer_h_per_kgN"], 2), 0.14, 0.01)

# Step 2: cycles and features
c = pd.read_csv(OUT / "cycles.csv")
check("cycles", len(c), 12623)
fd = pd.read_csv(OUT / "features_daily.csv")
check("days in feature table", len(fd), 243)
check("median nitrification rate", round(c.nit_rate.median(), 2), 0.28, 0.01)

# Step 3: states
p = pd.read_csv(OUT / "state_profile.csv", index_col=0)
check("number of states", len(p), 4)
check("days per state (S0..S3)", tuple(p["days"]), (46, 51, 88, 57))
model = json.load(open(OUT / "som_model.json"))
check("map size", (model["rows"], model["cols"]), (9, 9))
check("novelty limit", round(model["novelty_limit"], 2), 0.58, 0.01)

print(f"\n{'ALL OK' if fails == 0 else f'{fails} check(s) FAILED'}")
raise SystemExit(1 if fails else 0)
