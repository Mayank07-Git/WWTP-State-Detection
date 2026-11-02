"""
Shared OPC UA settings. Addresses come from environment variables, so the same code runs
on your laptop (localhost) and inside Docker (service name 'opcua-server').
"""
import os
import time
from pathlib import Path
from asyncua.sync import Client

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("OPCUA_URL", "opc.tcp://localhost:4840/kerncs/")
MODEL = ROOT / "outputs" / "som_model.json"


def connect(url: str = URL, tries: int = 60) -> Client:
    """Connect, retrying for up to ~2 minutes (in Docker the server may still be starting)."""
    for i in range(tries):
        try:
            c = Client(url)
            c.connect()
            print(f"connected to {url}", flush=True)
            return c
        except Exception as e:                      # server not up yet
            print(f"waiting for OPC UA server at {url} ({i + 1}/{tries}): {e.__class__.__name__}", flush=True)
            time.sleep(2)
    raise SystemExit(f"could not connect to {url}")


def wait_for_model(path: Path = MODEL):
    """The online services need the trained model from the offline pipeline."""
    while not path.exists():
        print(f"waiting for {path.name} - run the pipeline first: docker compose run --rm pipeline", flush=True)
        time.sleep(10)
