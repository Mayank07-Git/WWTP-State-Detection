"""
Runs the whole OFFLINE pipeline in the right order (data -> clean -> KPIs -> features -> SOM states).
Run:  python src/pipeline.py          (Docker: docker compose run --rm pipeline)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["load_data.py", "kpis.py", "figures.py", "features.py", "states.py"]

if not (ROOT / "data" / "raw.csv").exists():
    sys.exit("data/raw.csv not found. Copy the professor's CSV into the data folder and name it raw.csv")
(ROOT / "outputs").mkdir(exist_ok=True)
for step in STEPS:
    t = time.time()
    print(f"\n=== {step} ===", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "src" / step)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"{step} failed - see the error above")
    print(f"--- {step} done in {time.time() - t:.0f} s", flush=True)
print("\nPipeline finished. Results are in the outputs folder.")
