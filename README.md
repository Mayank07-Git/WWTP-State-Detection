# Kern CS – state detection for a wastewater treatment plant

Case Study 8 (TH Köln, supervisor Prof. Dr. Peter Kern).
Detect the operating state of an intermittently aerated activated-sludge plant with a Self-Organizing Map,
measure energy KPIs per state, and show state + suggested setpoints live over OPC UA.

```
CSV (1-min plant data) -> cleaning -> daily features -> SOM (9x9) -> Ward clustering -> 4 states
                                                                                 |
                       KPIs per state  +  suggested DO setpoint / aeration share per state
                                                                                 |
OPC UA replay server -> state client (every simulated hour) -> StateEngine tags -> web dashboard
```

**New to Docker or Git? Start with [docs/SETUP_DOCKER_GIT.md](docs/SETUP_DOCKER_GIT.md).**

## Documentation per step

| Step | Doc | Code |
| --- | --- | --- |
| 1 Cleaning, data-quality flags, KPIs | [docs/01_cleaning_flags_kpis.md](docs/01_cleaning_flags_kpis.md) | `load_data.py`, `kpis.py`, `figures.py` |
| 2 Cycle table and daily features | [docs/02_cycles_daily_features.md](docs/02_cycles_daily_features.md) | `features.py` |
| 3 SOM, 4 states, KPIs and setpoints per state | [docs/03_som_states_setpoints.md](docs/03_som_states_setpoints.md) | `som.py`, `states.py` |
| 4 OPC UA replay server, state client, web dashboard | [docs/04_opcua_online_dashboard.md](docs/04_opcua_online_dashboard.md) | `opcua_server.py`, `state_client.py`, `dashboard_web.py` |
| 5 Autoencoder vs SOM comparison | [docs/05_autoencoder_comparison.md](docs/05_autoencoder_comparison.md) | `compare_autoencoder.py` |

After running the pipeline, `python src/check_results.py` confirms you get the reference results (all lines OK).

## Quick start (Docker)

1. Copy the plant CSV to `data/raw.csv` (not in Git: confidential).
2. Run:

```
docker compose build
docker compose run --rm pipeline     # offline: data -> states (~1 min)
docker compose run --rm pipeline python src/check_results.py   # all OK?
docker compose up                    # live: OPC UA server + state client + dashboard
```

Dashboard: http://localhost:8501 · OPC UA: `opc.tcp://localhost:4840/kerncs/` · Stop: `Ctrl+C`, then `docker compose down`

## Quick start (without Docker)

```
python -m pip install --user -r requirements.txt
python src/pipeline.py
python src/opcua_server.py           # terminal 1
python src/state_client.py           # terminal 2
streamlit run src/dashboard_web.py   # terminal 3
```

## Code

| File | Role |
| --- | --- |
| `src/pipeline.py` | runs the offline steps below in order |
| `src/load_data.py` | load + cleaning rules (`apply_rules` is reused online) |
| `src/kpis.py` | daily / monthly KPIs |
| `src/figures.py` | analysis figures fig1–fig6 |
| `src/features.py` | cycle table, `window_features()` (same code offline and online) |
| `src/som.py` | numpy SOM, Ward clustering, silhouette, save/load model |
| `src/states.py` | trains the SOM, picks states, KPIs and setpoint suggestion per state |
| `src/opcua_server.py` | replays the CSV as OPC UA tags (stands in for the plant) |
| `src/state_client.py` | reads tags, computes the state, writes it back to the server |
| `src/dashboard_web.py` | web dashboard (Streamlit), the Docker version |
| `src/dashboard.py` | desktop dashboard (matplotlib window), laptop only |
| `src/opcua_common.py` | OPC UA address from the `OPCUA_URL` environment variable, connection retry |
| `src/compare_autoencoder.py` | autoencoder + k-means and plain k-means vs SOM states, anomaly score |
| `src/check_results.py` | checks your run against the reference results of the first dataset |

## Settings

| Where | Setting |
| --- | --- |
| `docker-compose.yml` | `REPLAY_START`, `REPLAY_SPEED` (simulated minutes per second) |
| `src/kpis.py`, `src/features.py` | `FLOW_TO_M3H` = 3.6 if inflow is in L/s |
| `src/load_data.py` | `LIMITS`, `FROZEN_MIN` (cleaning rules) |
| `src/states.py` | map size, number of states `K` |

## Safety note

The engine only gives advice and never writes to the plant. The demo OPC UA server has no encryption or login;
a real plant connection must be read-only and use certificates (Basic256Sha256) and a user account.
