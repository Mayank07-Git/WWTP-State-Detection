"""
WEB DASHBOARD (Streamlit) - the Docker version of dashboard.py.
A container has no screen, so the dashboard is a web page: open http://localhost:8501

It is an ordinary OPC UA client: it reads the plant tags and the StateEngine results.
Run locally:   streamlit run src/dashboard_web.py
Run in Docker: started automatically by docker compose (service 'dashboard')
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so 'streamlit run' finds our modules

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from opcua_common import connect, MODEL, URL
from opcua_server import NAMESPACE
from som import load_model

REFRESH_S = 2
COLORS = plt.get_cmap("tab10")
st.set_page_config(page_title="WWTP plant state", layout="wide")


@st.cache_resource
def get_model():
    return load_model(MODEL)


@st.cache_resource
def get_nodes():
    c = connect(tries=5)
    idx = c.get_namespace_index(NAMESPACE)
    plant = c.nodes.objects.get_child(f"{idx}:Plant")
    eng = c.nodes.objects.get_child(f"{idx}:StateEngine")
    p = {n: plant.get_child(f"{idx}:{n}") for n in
         ["SimTime", "bl1_nh4nitri", "bl1_o2", "bl1_o2_soll", "bl1_phase_soll", "bl1_temp", "zulauf_menge"]}
    e = {n: eng.get_child(f"{idx}:{n}") for n in
         ["State", "StateName", "Node", "Novelty", "Unknown", "SuggestedMode", "SuggestedDoSp",
          "SuggestedAerShare", "ActualDoSp24h", "ActualAerShare24h", "LastUpdate"]}
    return c, p, e


if not MODEL.exists():
    st.error("No trained model yet. Run the pipeline first:  docker compose run --rm pipeline")
    st.stop()
m = get_model()
som, node_state = m["som"], m["node_state"]

try:
    client, p_nodes, e_nodes = get_nodes()
    pv = dict(zip(p_nodes, client.read_values(list(p_nodes.values()))))
    ev = dict(zip(e_nodes, client.read_values(list(e_nodes.values()))))
except Exception as ex:                                   # server not reachable (yet)
    get_nodes.clear()
    st.warning(f"Waiting for the OPC UA server at {URL} ... ({ex.__class__.__name__})")
    time.sleep(3)
    st.rerun()

# ---------------- keep history between refreshes
ss = st.session_state
ss.setdefault("hist", [])
ss.setdefault("path", [])
ss.setdefault("last_eval", None)
if pv["SimTime"]:
    ss.hist.append({"t": pd.Timestamp(pv["SimTime"]), "NH4-N lane 1": pv["bl1_nh4nitri"],
                    "DO lane 1": pv["bl1_o2"], "DO setpoint": pv["bl1_o2_soll"], "state": ev["State"]})
    ss.hist = ss.hist[-3000:]
if ev["Node"] >= 0 and ev["LastUpdate"] != ss.last_eval:
    ss.path = (ss.path + [ev["Node"]])[-24:]
    ss.last_eval = ev["LastUpdate"]

# ---------------- layout
st.title("Wastewater plant: live state")
st.caption(f"OPC UA server {URL}  ·  simulated plant time {str(pv['SimTime'])[:16].replace('T', ' ')} UTC  ·  "
           "suggestions are advice only, nothing is written to the plant")
left, right = st.columns([1, 1.3])

with left:
    R, C = som.rows, som.cols
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(node_state.reshape(R, C), cmap="tab10", vmin=0, vmax=9, alpha=0.55)
    for s in np.unique(node_state):
        r, c = som.pos[node_state == s].mean(0)
        ax.text(c, r, f"S{s}", ha="center", va="center", fontsize=13, fontweight="bold", color="white")
    if ss.path:
        pr = [som.pos[n] for n in ss.path]
        ax.plot([p[1] for p in pr], [p[0] for p in pr], "-", color="k", lw=1, alpha=0.5)
        ax.plot(pr[-1][1], pr[-1][0], "o", ms=20, mfc="none", mec="red" if ev["Unknown"] else "k", mew=3)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("SOM state map: ring = now, line = last 24 h", fontsize=10, loc="left")
    st.pyplot(fig, clear_figure=True)

with right:
    st_ = ev["State"]
    if ev["Unknown"]:
        st.error(f"UNKNOWN condition (novelty {ev['Novelty']:.2f} > {m['novelty_limit']:.2f}): check sensors")
    elif st_ < 0:
        st.info("Waiting for the state client (needs 12 simulated hours of data) ...")
    else:
        st.subheader(ev["StateName"])
        st.caption(f"map node {ev['Node']}  ·  novelty {ev['Novelty']:.2f} (limit {m['novelty_limit']:.2f})")
    if st_ >= 0:
        a = ev["ActualAerShare24h"]
        actual_mode = "continuous" if a > 95 else ("partly continuous" if a > 70 else "intermittent")
        st.table(pd.DataFrame({
            "now (last 24 h)": [actual_mode, f"{ev['ActualDoSp24h']:.2f}", f"{ev['ActualAerShare24h']:.0f}"],
            "suggested for this state": [ev["SuggestedMode"], f"{ev['SuggestedDoSp']:.2f}",
                                         f"{ev['SuggestedAerShare']:.0f}"]},
            index=["Aeration mode", "DO setpoint [mg/L]", "Aerated time [%]"]))
        if actual_mode != ev["SuggestedMode"]:
            st.warning(f"Plant runs {actual_mode}; for this state the best past days ran {ev['SuggestedMode']}.")

if len(ss.hist) > 2:
    h = pd.DataFrame(ss.hist).set_index("t")
    h = h[h.index >= h.index[-1] - pd.Timedelta("2D")]
    st.markdown("**Last 2 days, lane 1** (mg/L)")
    st.line_chart(h[["NH4-N lane 1", "DO lane 1", "DO setpoint"]], height=260)

time.sleep(REFRESH_S)
st.rerun()
