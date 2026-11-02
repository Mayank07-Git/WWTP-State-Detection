"""
OPC UA STATE CLIENT  (the "state engine": runs next to the plant, never controls it)

Every simulated minute : read the 14 plant tags from the OPC UA server into a 24 h buffer.
Every simulated hour   : clean the buffer (same rules as offline) -> features (same code as offline)
                         -> SOM -> state + novelty -> look up the suggested setpoints
                         -> WRITE the result back to the server's StateEngine folder.

Run (after the server):  python src/state_client.py
Needs: outputs/som_model.json  (from states.py)
Writes: outputs/live_states.csv (one row per evaluation)
"""
import argparse
import time
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
from asyncua import ua
from load_data import apply_rules
from features import cycle_table, window_features
from som import load_model
from opcua_server import TAGS, NAMESPACE
from opcua_common import connect, wait_for_model, MODEL

ROOT = Path(__file__).resolve().parents[1]


def to_vector(f: dict, m: dict, last_rates: dict) -> np.ndarray:
    """Feature dict -> scaled vector, exactly as in states.py."""
    v = []
    for name in m["features"]:
        x = f[name]
        if name in ("nit_rate", "deni_rate"):            # no cycles (continuous aeration) -> last value
            x = last_rates[name] if (x is None or np.isnan(x)) else x
            last_rates[name] = x
        if name in m["log_features"]:
            x = np.log(x)
        v.append(x)
    v = (np.array(v, dtype=float) - m["lo"]) / (m["hi"] - m["lo"])
    return np.clip(v, 0, 1)


def main(every_min: int, warmup_h: int):
    wait_for_model()
    m = load_model(MODEL)
    som, node_state = m["som"], m["node_state"]
    client = connect()
    idx = client.get_namespace_index(NAMESPACE)
    plant = client.nodes.objects.get_child(f"{idx}:Plant")
    engine = client.nodes.objects.get_child(f"{idx}:StateEngine")
    sim_time = plant.get_child(f"{idx}:SimTime")
    tag_nodes = [plant.get_child(f"{idx}:{t}") for t in TAGS]
    out = {n: engine.get_child(f"{idx}:{n}") for n in
           ["State", "StateName", "Node", "Novelty", "Unknown", "SuggestedMode", "SuggestedDoSp",
            "SuggestedAerShare", "ActualDoSp24h", "ActualAerShare24h", "LastUpdate"]}

    buf = deque(maxlen=24 * 60)                      # last 24 h of 1-minute rows
    last_ts, last_eval = None, None
    last_rates = {"nit_rate": 0.27, "deni_rate": 0.83}   # training medians as a start value
    log_path = ROOT / "outputs" / "live_states.csv"
    log_rows = []
    try:
        while True:
            ts = sim_time.read_value()
            if not ts or ts == last_ts:
                time.sleep(0.01)
                continue
            last_ts = ts
            values = client.read_values(tag_nodes)     # one network call for all 14 tags
            t = pd.Timestamp(ts)
            buf.append([t] + [float(v) for v in values])

            ready = (buf[-1][0] - buf[0][0]) >= pd.Timedelta(hours=warmup_h)
            due = last_eval is None or (t - last_eval) >= pd.Timedelta(minutes=every_min)
            if not (ready and due):
                continue
            last_eval = t

            # ---- same pipeline as offline ---------------------------------------------
            df = pd.DataFrame(list(buf), columns=["timestamp"] + TAGS).set_index("timestamp")
            df = df[~df.index.duplicated()].asfreq("1min")
            clean, _ = apply_rules(df)
            f = window_features(clean, cycle_table(clean))
            x = to_vector(f, m, last_rates)
            node, dist = som.bmu(x)
            node, dist = int(node[0]), float(dist[0])
            state = int(node_state[node])
            unknown = dist > m["novelty_limit"]
            sp = m["setpoints"][str(state)]

            # ---- publish the result to the OPC UA server --------------------------------
            out["State"].write_value(ua.Variant(-1 if unknown else state, ua.VariantType.Int32))
            out["StateName"].write_value(ua.Variant("UNKNOWN condition - check sensors" if unknown
                                                    else m["state_names"][str(state)], ua.VariantType.String))
            out["Node"].write_value(ua.Variant(node, ua.VariantType.Int32))
            out["Novelty"].write_value(ua.Variant(dist, ua.VariantType.Double))
            out["Unknown"].write_value(ua.Variant(bool(unknown), ua.VariantType.Boolean))
            out["SuggestedMode"].write_value(ua.Variant(sp["mode"], ua.VariantType.String))
            out["SuggestedDoSp"].write_value(ua.Variant(float(sp["do_sp"] or 0), ua.VariantType.Double))
            out["SuggestedAerShare"].write_value(ua.Variant(float(sp["aer_share"] or 0), ua.VariantType.Double))
            out["ActualDoSp24h"].write_value(ua.Variant(float(f["do_sp"]), ua.VariantType.Double))
            out["ActualAerShare24h"].write_value(ua.Variant(float(f["aer_share"]), ua.VariantType.Double))
            out["LastUpdate"].write_value(ua.Variant(ts, ua.VariantType.String))

            log_rows.append({"sim_time": ts, "state": state, "unknown": unknown, "node": node,
                             "novelty": round(dist, 3), "temp": round(f["temp"], 2),
                             "aer_share_24h": round(f["aer_share"], 1), "do_sp_24h": round(f["do_sp"], 2),
                             "suggested_do_sp": sp["do_sp"], "suggested_aer_share": sp["aer_share"]})
            pd.DataFrame(log_rows).to_csv(log_path, index=False)
            print(flush=True, *[f"{ts[:16]}  {'UNKNOWN! nearest ' if unknown else ''}{m['state_names'][str(state)]:<38}"
                  f" node {node:>2}  novelty {dist:.2f}   DO sp now {f['do_sp']:.2f} -> suggest {sp['do_sp']}"
                  f"   aerated {f['aer_share']:.0f}% -> suggest {sp['aer_share']}%"])
    except KeyboardInterrupt:
        print("stopped")
    finally:
        client.disconnect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=60, help="evaluate every N simulated minutes")
    ap.add_argument("--warmup", type=int, default=12, help="hours of data needed before the first state")
    a = ap.parse_args()
    main(a.every, a.warmup)
