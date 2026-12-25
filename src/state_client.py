"""
OPC UA STATE CLIENT  (the "state engine": runs next to the plant, never controls it)

Every simulated minute : receive the plant Row (time + 14 tags) by OPC UA SUBSCRIPTION into a true
                         24 h window. A subscription is queued by the server, so no minute is lost
                         even when this client is busy (plain polling lost minutes on slow laptops).
Every simulated hour   : clean the buffer (same rules as offline) -> features (same code as offline)
                         -> SOM -> state + novelty -> look up the suggested setpoints
                         -> WRITE the result back to the server's StateEngine folder.

Run (after the server):  python src/state_client.py
Needs: outputs/som_model.json  (from states.py)
Writes: outputs/live_states.csv (one row per evaluation)
"""
import argparse
import queue
import time
from pathlib import Path
import numpy as np
import pandas as pd
from asyncua import ua
from data import apply_rules
from features import cycle_table, window_features
from states import load_model
from opcua_server import TAGS, NAMESPACE, connect, wait_for_model, MODEL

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
    row_node = plant.get_child(f"{idx}:Row")
    out = {n: engine.get_child(f"{idx}:{n}") for n in
           ["State", "StateName", "Node", "Novelty", "Unknown", "SuggestedMode", "SuggestedDoSp",
            "SuggestedAerShare", "ActualDoSp24h", "ActualAerShare24h", "LastUpdate", "DataCoverage24h"]}

    # SUBSCRIPTION instead of polling: the server queues every new Row for us, so no minute is
    # lost even while we are busy computing a state (polling missed minutes on slow laptops).
    rows_in = queue.Queue()

    class Handler:
        def datachange_notification(self, node, val, data):
            rows_in.put(list(val))

    sub = client.create_subscription(50, Handler())             # server sends news every 50 ms
    sub.subscribe_data_change(row_node, queuesize=100000)        # keep every change, never drop

    buf = {}                                                     # timestamp -> 14 values
    last_eval, missed = None, 0
    last_rates = {"nit_rate": 0.27, "deni_rate": 0.83}   # training medians as a start value
    log_path = ROOT / "outputs" / "live_states.csv"
    log_rows = []
    try:
        while True:
            try:
                r = rows_in.get(timeout=1)
            except queue.Empty:
                continue
            if r[0] == 0:                                        # initial empty value of the server
                continue
            t = pd.Timestamp(int(round(r[0] * 6e10)), tz="UTC")
            if buf and (t - max(buf)) > pd.Timedelta(minutes=1):
                missed += int((t - max(buf)) / pd.Timedelta(minutes=1)) - 1
            buf[t] = r[1:]
            for old in [k for k in buf if k <= t - pd.Timedelta(hours=24)]:   # true 24 h window
                del buf[old]
            ts = t.isoformat()

            ready = (t - min(buf)) >= pd.Timedelta(hours=warmup_h)
            due = last_eval is None or (t - last_eval) >= pd.Timedelta(minutes=every_min)
            if not (ready and due):
                continue
            last_eval = t
            span_min = (t - min(buf)) / pd.Timedelta(minutes=1) + 1
            coverage = 100 * len(buf) / span_min
            out["DataCoverage24h"].write_value(ua.Variant(float(coverage), ua.VariantType.Double))
            if coverage < 80:                                    # too many gaps: do not guess
                out["State"].write_value(ua.Variant(-1, ua.VariantType.Int32))
                out["StateName"].write_value(ua.Variant(f"not enough data ({coverage:.0f} % of minutes received)",
                                                        ua.VariantType.String))
                out["LastUpdate"].write_value(ua.Variant(ts, ua.VariantType.String))
                print(f"{ts[:16]}  skipped: only {coverage:.0f} % of minutes in the window", flush=True)
                continue

            # ---- same pipeline as offline ---------------------------------------------
            df = pd.DataFrame.from_dict(buf, orient="index", columns=TAGS).sort_index().asfreq("1min")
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
                             "coverage_%": round(coverage, 1), "missed_minutes_total": missed,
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
