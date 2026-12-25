"""
OPC UA REPLAY SERVER  (stands in for the plant's SCADA/PLC until we get real access)

Plays the professor's CSV back, minute by minute, faster than real time, as OPC UA variables.
It also offers writable "StateEngine" variables, where the state client publishes its result,
so any OPC UA client (our dashboard, a SCADA, UaExpert) can read the plant state.

Address space:
  Objects/
    Plant/        SimTime + the 14 raw tags (zulauf_nh4, bl1_o2, ...)      <- read-only
    StateEngine/  State, StateName, Node, Novelty, Unknown,
                  SuggestedMode, SuggestedDoSp, SuggestedAerShare,
                  ActualDoSp24h, ActualAerShare24h, LastUpdate            <- written by state_client

Run:   python src/opcua_server.py --speed 10 --start 2025-11-01
       (--speed = simulated minutes per real second; 10 -> one plant day in 2.4 minutes)
Test:  open UaExpert, connect to opc.tcp://localhost:4840/kerncs/

Security note: this demo uses NO encryption and NO login, which is fine on your own laptop only.
A real plant connection must be read-only, use Basic256Sha256 + certificates and a user account.
"""
import argparse
import asyncio
import math
import os
from pathlib import Path
import pandas as pd
from asyncua import Server, ua
from asyncua.sync import Client
import time

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "opc.tcp://0.0.0.0:4840/kerncs/"
NAMESPACE = "urn:kerncs:wwtp"
TAGS = ["zulauf_nh4", "zulauf_menge",
        "bl1_phase_soll", "bl1_no3nitri", "bl1_nh4nitri", "bl1_o2", "bl1_o2_soll", "bl1_temp",
        "bl2_phase_soll", "bl2_no3nitri", "bl2_nh4nitri", "bl2_o2", "bl2_o2_soll", "bl2_temp"]
ENGINE_VARS = {"State": (-1, ua.VariantType.Int32), "StateName": ("waiting for data", ua.VariantType.String),
               "Node": (-1, ua.VariantType.Int32), "Novelty": (0.0, ua.VariantType.Double),
               "Unknown": (False, ua.VariantType.Boolean), "SuggestedMode": ("", ua.VariantType.String),
               "SuggestedDoSp": (0.0, ua.VariantType.Double), "SuggestedAerShare": (0.0, ua.VariantType.Double),
               "ActualDoSp24h": (0.0, ua.VariantType.Double), "ActualAerShare24h": (0.0, ua.VariantType.Double),
               "LastUpdate": ("", ua.VariantType.String), "DataCoverage24h": (0.0, ua.VariantType.Double)}


# ---------------------------------------------------------------- shared client helpers (state client, dashboard)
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


async def main(speed: float, start: str, csv: Path):
    data = pd.read_csv(csv)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    data = data.loc[pd.Timestamp(start, tz="UTC"):]
    print(f"replaying {len(data)} minutes from {data.index[0]} at {speed} sim-min per second")

    server = Server()
    await server.init()
    server.set_endpoint(ENDPOINT)
    server.set_server_name("Kern CS - WWTP replay server")
    idx = await server.register_namespace(NAMESPACE)

    plant = await server.nodes.objects.add_object(idx, "Plant")
    sim_time = await plant.add_variable(idx, "SimTime", "", ua.VariantType.String)
    tag_nodes = {t: await plant.add_variable(idx, t, 0.0, ua.VariantType.Double) for t in TAGS}
    # Row = [minutes since 1970, the 14 tags in TAGS order]: one value per minute, so a client that
    # subscribes to it receives every minute complete and in order (the server queues them)
    row_node = await plant.add_variable(idx, "Row", [0.0] * (len(TAGS) + 1), ua.VariantType.Double)

    engine = await server.nodes.objects.add_object(idx, "StateEngine")
    for name, (init, vtype) in ENGINE_VARS.items():
        node = await engine.add_variable(idx, name, init, vtype)
        await node.set_writable()                     # the state client writes its result here

    async with server:
        print(f"server running at {ENDPOINT.replace('0.0.0.0', 'localhost')}  (Ctrl+C to stop)")
        for ts, row in data.iterrows():
            for t in TAGS:
                v = row[t]
                await tag_nodes[t].write_value(float(v) if not pd.isna(v) else math.nan, ua.VariantType.Double)
            await sim_time.write_value(ts.isoformat(), ua.VariantType.String)   # written last = "row complete"
            vals = [ts.value / 6e10] + [float(row[t]) if not pd.isna(row[t]) else math.nan for t in TAGS]
            await row_node.write_value(vals, ua.VariantType.Double)
            await asyncio.sleep(1 / speed)
        print("end of data")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=float(os.environ.get("REPLAY_SPEED", 10)),
                    help="simulated minutes per real second")
    ap.add_argument("--start", default=os.environ.get("REPLAY_START", "2025-11-01"),
                    help="first day to replay (UTC)")
    ap.add_argument("--csv", default=str(ROOT / "data" / "raw.csv"))
    a = ap.parse_args()
    try:
        asyncio.run(main(a.speed, a.start, Path(a.csv)))
    except KeyboardInterrupt:
        print("stopped")
