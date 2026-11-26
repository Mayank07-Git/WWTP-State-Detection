"""
Runs the NEW-DATA part (second delivery, Aug 2025 - Sep 2026) in the right order:
merge old + new data -> KPIs A/B (air) -> KPIs C-G (extra) -> figures. Everything is written to outputs/.
Needs: data/raw.csv and data/wiski_anonym/*.csv
Run:  python src/pipeline_air.py          (Docker: docker compose run --rm air-kpis)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["merge_data.py", "kpis_air.py", "kpis_extra.py", "figures_air.py"]

for need in [ROOT / "data" / "raw.csv", ROOT / "data" / "wiski_anonym"]:
    if not need.exists():
        sys.exit(f"{need.relative_to(ROOT)} not found - see docs/06_new_data_and_air_kpis.md")
for step in STEPS:
    t = time.time()
    print(f"\n=== {step} ===", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "src" / step)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"{step} failed - see the error above")
    print(f"--- {step} done in {time.time() - t:.0f} s", flush=True)
print("\nNew-data KPIs finished. Results and figures are in the outputs folder.")
