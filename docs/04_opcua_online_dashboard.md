# Step 4: OPC UA replay server, state client and web dashboard

**Goal:** run the trained model **live**: plant values arrive over OPC UA, the plant state is computed every simulated hour, and state + suggested setpoints are shown on a dashboard and published back over OPC UA.

| | |
| --- | --- |
| Input | `data/raw.csv` (replayed), `outputs/som_model.json` (from Step 3) |
| Code | `src/opcua_server.py`, `src/state_client.py`, `src/dashboard_web.py`, `src/opcua_common.py` (`src/dashboard.py` = desktop window, laptop only) |
| Run (Docker) | `docker compose up` → http://localhost:8501 |
| Run (laptop) | 3 terminals: `python src/opcua_server.py` · `python src/state_client.py` · `streamlit run src/dashboard_web.py` |
| Output | live dashboard, `StateEngine` OPC UA tags, `outputs/live_states.csv` |

## 4.1 Architecture

```
opcua_server.py ── 14 plant tags ──► state_client.py ── writes result ──► opcua_server.py
(replays the CSV,                    (24 h buffer → clean → features      (StateEngine/ folder)
 stands in for the plant)             → SOM → state, every sim. hour)           │
                                                                                ▼
                                                                  dashboard_web.py / UaExpert / SCADA
```

The state engine **only gives advice. It never writes to the plant tags.**

## 4.2 OPC UA address space (`opc.tcp://localhost:4840/kerncs/`, namespace `urn:kerncs:wwtp`)

| Folder | Variable | Type | Written by |
| --- | --- | --- | --- |
| `Plant` | `SimTime` + the 14 CSV columns (`zulauf_nh4`, `bl1_o2`, ...) | String / Double | replay server (read-only for clients) |
| `StateEngine` | `State` (−1 = unknown), `StateName`, `Node`, `Novelty`, `Unknown` | Int32 / String / Double / Boolean | state client |
| | `SuggestedMode`, `SuggestedDoSp`, `SuggestedAerShare` | String / Double | state client |
| | `ActualDoSp24h`, `ActualAerShare24h`, `LastUpdate` | Double / String | state client |

`SimTime` is written last in each minute, so a client that sees a new `SimTime` knows the row is complete.

## 4.3 The replay server

- Reads the CSV and writes one row per simulated minute.
- `REPLAY_SPEED` = simulated minutes per real second (10 → one plant day in 2.4 minutes).
- `REPLAY_START` = first replayed day. Use 2026-01-14 to watch the switch to continuous aeration on 15 Jan.
- Settings are environment variables (in `docker-compose.yml`) or `--speed` / `--start` arguments.

## 4.4 The state client

1. Connects to `OPCUA_URL` and retries for ~2 min if the server is not up yet.
2. Waits until `outputs/som_model.json` exists.
3. Every new `SimTime`: reads the 14 tags (one network call) into a 24-hour buffer.
4. After 12 simulated hours, and then every simulated hour, it runs the **same code as offline**:
    - `apply_rules()` (Step 1)
    - `cycle_table()` + `window_features()` (Step 2)
    - scale + SOM best node (Step 3)
5. Then it looks up the state → suggested setpoints, checks novelty > 0.58 → `Unknown`, writes everything to `StateEngine`, and logs to `outputs/live_states.csv`.
6. No cycles in the window (continuous aeration) → the last known rates are used.

## 4.5 The web dashboard

An ordinary OPC UA client (like a SCADA screen), refreshed every 2 s:

- SOM state map with the current position (ring) and the last 24 hours (line)
- current state name, node, novelty; red warning if unknown
- table: aeration mode, DO setpoint, aerated time, **now (last 24 h) vs suggested for this state**
- warning when the plant runs a different mode than the best past days
- trend of the last 2 days: NH₄, DO, DO setpoint (lane 1)

## 4.6 Reference behaviour (replay from 2026-01-14)

- The first state appears after 12 simulated hours: S1 "cold & wet, diluted inflow", novelty ≈ 0.2.
- From 15 Jan ~10:00 UTC the plant switches to continuous aeration. Aerated time in the last 24 h climbs to ~99 %. The mode shows "partly continuous", then "continuous", while the suggestion stays "intermittent, ~48 %".
- No `Unknown` during January.

## 4.7 Checking with UaExpert (optional)

Install UaExpert (free, Unified Automation) → *Add server* → custom URL `opc.tcp://localhost:4840/kerncs/` → *None* security → browse `Objects/Plant` and `Objects/StateEngine`, and drag variables into the data view.

## 4.8 Security note (demo vs real plant)

The demo server has no encryption and no login: fine on a laptop only. A real plant connection must be:

- **read-only** for plant tags
- **Basic256Sha256** with certificates, and a user account
- ideally through a DMZ / OPC UA aggregation server, never directly into the control network

The state engine should publish only into its own namespace.
