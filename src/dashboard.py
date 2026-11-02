"""
LIVE DASHBOARD  (an ordinary OPC UA client, like a SCADA screen would be)

Reads the plant tags and the StateEngine results from the OPC UA server and shows:
  - the SOM state map with the plant's current position and its recent path
  - current state, novelty warning, suggested vs actual setpoints
  - trends: ammonium, DO and DO setpoint (lane 1), coloured by state

Run (after server and state client):  python src/dashboard.py
Save one picture instead of a window:  python src/dashboard.py --snapshot outputs/fig11_dashboard.png --after 60
"""
import argparse
import time
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from som import load_model
from opcua_server import NAMESPACE
from opcua_common import connect, MODEL

ROOT = Path(__file__).resolve().parents[1]
COLORS = plt.get_cmap("tab10")


def main(snapshot: str | None, after: float):
    if snapshot:
        matplotlib.use("Agg")
    m = load_model(MODEL)
    som, node_state = m["som"], m["node_state"]
    R, C = som.rows, som.cols

    client = connect()
    idx = client.get_namespace_index(NAMESPACE)
    plant = client.nodes.objects.get_child(f"{idx}:Plant")
    eng = client.nodes.objects.get_child(f"{idx}:StateEngine")
    p_nodes = {n: plant.get_child(f"{idx}:{n}") for n in ["SimTime", "bl1_nh4nitri", "bl1_o2", "bl1_o2_soll",
                                                            "bl1_phase_soll", "bl1_temp", "zulauf_menge"]}
    e_nodes = {n: eng.get_child(f"{idx}:{n}") for n in ["State", "StateName", "Node", "Novelty", "Unknown",
                                                         "SuggestedMode", "SuggestedDoSp", "SuggestedAerShare",
                                                         "ActualDoSp24h", "ActualAerShare24h", "LastUpdate"]}
    hist = deque(maxlen=2000)        # trend points
    path = deque(maxlen=24)          # last 24 map positions (= 24 h with hourly evaluation)

    plt.ion() if not snapshot else None
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1, 1.25])
    ax_map, ax_txt = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_tr = fig.add_subplot(gs[1, :])
    t0, last_node = time.time(), None
    while True:
        pv = dict(zip(p_nodes, client.read_values(list(p_nodes.values()))))
        ev = dict(zip(e_nodes, client.read_values(list(e_nodes.values()))))
        if pv["SimTime"]:
            hist.append((pd.Timestamp(pv["SimTime"]), pv["bl1_nh4nitri"], pv["bl1_o2"], pv["bl1_o2_soll"],
                         pv["bl1_phase_soll"], ev["State"]))
        if ev["Node"] >= 0 and ev["LastUpdate"] != last_node:
            path.append(ev["Node"]); last_node = ev["LastUpdate"]

        # ---------------- map
        ax_map.clear()
        ax_map.imshow(node_state.reshape(R, C), cmap="tab10", vmin=0, vmax=9, alpha=0.55)
        for s in np.unique(node_state):
            r, c = som.pos[node_state == s].mean(0)
            ax_map.text(c, r, f"S{s}", ha="center", va="center", fontsize=12, fontweight="bold", color="white")
        if path:
            pr = [som.pos[n] for n in path]
            ax_map.plot([p[1] for p in pr], [p[0] for p in pr], "-", color="k", lw=1, alpha=0.5)
            ax_map.plot(pr[-1][1], pr[-1][0], "o", ms=18, mfc="none", mec="red" if ev["Unknown"] else "k", mew=3)
        ax_map.set_xticks([]); ax_map.set_yticks([])
        ax_map.set_title("Plant state map (SOM): ring = now, line = last 24 h", loc="left", fontsize=10)

        # ---------------- text panel
        ax_txt.clear(); ax_txt.axis("off")
        st = ev["State"]
        col = "red" if ev["Unknown"] else (COLORS(st) if st >= 0 else "grey")
        ax_txt.text(0, 0.95, f"Simulated plant time: {str(pv['SimTime'])[:16].replace('T', '  ')} UTC", fontsize=11)
        ax_txt.text(0, 0.80, f"State: {'S' + str(st) if st >= 0 else '-'}", fontsize=22, fontweight="bold", color=col)
        ax_txt.text(0, 0.68, ev["StateName"], fontsize=13, color=col)
        ax_txt.text(0, 0.57, f"Novelty {ev['Novelty']:.2f}  (limit {m['novelty_limit']:.2f})"
                    + ("   -> UNKNOWN, check sensors" if ev["Unknown"] else "   -> known condition"), fontsize=10)
        rows = [("", "now (last 24 h)", "suggested for this state"),
                ("Aeration mode", "continuous" if ev["ActualAerShare24h"] > 95 else "intermittent", ev["SuggestedMode"]),
                ("DO setpoint [mg/L]", f"{ev['ActualDoSp24h']:.2f}", f"{ev['SuggestedDoSp']:.2f}"),
                ("Aerated time [%]", f"{ev['ActualAerShare24h']:.0f}", f"{ev['SuggestedAerShare']:.0f}")]
        for i, (a, b, c) in enumerate(rows):
            y = 0.42 - i * 0.1
            ax_txt.text(0.0, y, a, fontsize=11, fontweight="bold" if i == 0 else "normal")
            ax_txt.text(0.42, y, b, fontsize=11, fontweight="bold" if i == 0 else "normal")
            ax_txt.text(0.72, y, c, fontsize=11, fontweight="bold", color="black" if i == 0 else col)
        ax_txt.text(0, -0.05, "Suggestions are advice only (best past days in the same state). The plant is not controlled.",
                    fontsize=8, color="grey")

        # ---------------- trends
        ax_tr.clear()
        if len(hist) > 2:
            h = pd.DataFrame(list(hist), columns=["t", "nh4", "do", "dosp", "phase", "state"]).set_index("t")
            h = h[h.index >= h.index[-1] - pd.Timedelta("2D")]
            ax_tr.plot(h.index, h.nh4, color="tab:orange", label="NH₄-N lane 1 [mg/L]")
            ax_tr.plot(h.index, h["do"], color="tab:blue", lw=0.8, label="DO lane 1 [mg/L]")
            ax_tr.step(h.index, h.dosp, color="k", lw=0.8, ls="--", where="post", label="DO setpoint")
            for s in h.state.unique():
                if s >= 0:
                    ax_tr.fill_between(h.index, 0, 0.05, where=h.state == s, color=COLORS(s),
                                       transform=ax_tr.get_xaxis_transform(), step="post", lw=0)
            ax_tr.set_ylim(-0.25, max(3, h[["nh4", "do"]].max().max() * 1.1))
            ax_tr.legend(loc="upper left", fontsize=8, ncol=3, frameon=False)
        ax_tr.set_title("Last 2 days (coloured strip at the bottom = state)", loc="left", fontsize=10)
        fig.tight_layout()

        if snapshot and time.time() - t0 > after:
            fig.savefig(snapshot, dpi=110); print("saved", snapshot); break
        if not snapshot:
            plt.pause(0.5)
            if not plt.fignum_exists(fig.number):
                break
        else:
            time.sleep(0.5)
    client.disconnect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=None, help="save one PNG instead of a live window")
    ap.add_argument("--after", type=float, default=60, help="seconds to wait before the snapshot")
    a = ap.parse_args()
    main(a.snapshot, a.after)
