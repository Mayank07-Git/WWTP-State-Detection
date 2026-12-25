"""
Runs the whole OFFLINE pipeline in order and then checks the results against reference values.

  1 data.py      merge + clean            2 kpis.py       KPIs (A-G with air flow)
  3 features.py  daily + 3 h windows      4 states.py     SOM baseline -> 4 states, setpoints
  5 figures.py   report figures           6 pca_tsne.py   correlation, PCA, t-SNE (3 h windows)

Run:  python src/pipeline.py            (Docker: docker compose run --rm pipeline)
Every check line should say OK. A FAIL means the code, the data or a library version differs.
When the team changes a rule ON PURPOSE, update the reference value here in the same commit.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
STEPS = [["data.py"], ["kpis.py"], ["features.py", "3h"], ["states.py"], ["figures.py"],
         ["pca_tsne.py", "3h", "tank"], ["pca_tsne.py", "3h", "process"]]


def check_results() -> int:
    """Reference values for the FIRST delivery (Aug 2025 - Mar 2026). Returns the number of failures."""
    fails = 0

    def check(name, got, ref, tol=0.0):
        nonlocal fails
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
    return fails


if __name__ == "__main__":
    if not (ROOT / "data" / "raw.csv").exists():
        sys.exit("data/raw.csv not found. Copy the professor's first CSV into the data folder and name it raw.csv")
    OUT.mkdir(exist_ok=True)
    for step in STEPS:
        if step[0] == "pca_tsne.py" and not (OUT / "features_3h.csv").exists():
            print("features_3h.csv not found (delivery 2 missing) -> PCA / t-SNE skipped")
            continue
        t = time.time()
        print(f"\n=== {' '.join(step)} ===", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "src" / step[0])] + step[1:], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"{step[0]} failed - see the error above")
        print(f"--- done in {time.time() - t:.0f} s", flush=True)
    print("\n=== checks ===")
    n = check_results()
    print(f"\n{'ALL OK' if n == 0 else f'{n} check(s) FAILED'}. Results are in the outputs folder.")
    raise SystemExit(1 if n else 0)
