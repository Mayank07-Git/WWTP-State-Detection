# Kern CS – state detection for a wastewater treatment plant

Case Study 8 (TH Köln, supervisor Prof. Dr. Peter Kern).
Find the operating states of an intermittently aerated activated-sludge plant from real 1-minute data,
measure energy and nitrogen KPIs, and show state + suggested setpoints live over OPC UA.

```
data/ (2 deliveries) -> 1 data -> 2 kpis -> 3 features -> 4 pca_tsne        (exploration)
                                                        -> 5 states (SOM)    (baseline, Kern et al. 2011)
OPC UA replay server -> state client (every simulated hour) -> web dashboard   (online)
```

**New to Docker or Git? Start with [docs/SETUP_DOCKER_GIT.md](docs/SETUP_DOCKER_GIT.md).**
Method, results and open questions: [docs/PROJECT_NOTES.md](docs/PROJECT_NOTES.md).

## Code: one file per step

| File | What it does | Main output (in `outputs/`) |
| --- | --- | --- |
| `src/data.py` | merge delivery 1 + 2, cleaning rules (`apply_rules`, also used online) | `clean_1min`, `flags_1min`, `merged_1min` |
| `src/kpis.py` | KPIs: aeration time per kg N; A–G with real air flow | `kpi_*.csv` |
| `src/features.py` | aeration cycles + daily table (SOM); window table per lane (3 h default) | `cycles`, `features_daily`, `features_3h` |
| `src/pca_tsne.py` | correlation matrix, PCA (scree, loadings), t-SNE | `pca_*`, `tsne_*` |
| `src/states.py` | SOM baseline: 9×9 map, 4 states, KPIs and setpoints per state | `som_model.json`, `state_*.csv` |
| `src/figures.py` | figures for report and slides | `fig*.png` |
| `src/pipeline.py` | runs all steps above + checks the results (must say ALL OK) | – |
| `src/opcua_server.py` | replays the data as OPC UA tags (stands in for the plant) + client helpers | – |
| `src/state_client.py` | reads the tags, computes the state every simulated hour, writes it back | `live_states.csv` |
| `src/dashboard.py` | web dashboard (Streamlit) | http://localhost:8501 |

## Data (not in Git – confidential)

```
data/raw.csv                    delivery 1 (Aug 2025 – Mar 2026)
data/wiski_anonym/*.csv         delivery 2 (Aug 2025 – Sep 2026), unzip the professor's zip here
```
Without delivery 2 the pipeline still runs; air-flow KPIs, window features and PCA are skipped.

## Run with Docker

```
docker compose build
docker compose run --rm pipeline     # all offline steps + checks (~1–2 min)
docker compose up                    # live: OPC UA server + state client + dashboard
```
Dashboard: http://localhost:8501 · OPC UA: `opc.tcp://localhost:4840/kerncs/` · Stop: `Ctrl+C`, then `docker compose down`
Other window size: `docker compose run --rm pipeline python src/features.py 6h` then `... python src/pca_tsne.py 6h tank`

## Run without Docker

```
python -m pip install --user -r requirements.txt
python src/pipeline.py
python src/opcua_server.py           # terminal 1
python src/state_client.py           # terminal 2
streamlit run src/dashboard.py       # terminal 3
```

## Settings

| Where | Setting |
| --- | --- |
| `docker-compose.yml` | `REPLAY_START`, `REPLAY_SPEED` (simulated minutes per second) |
| `src/kpis.py`, `src/features.py` | `FLOW_TO_M3H` = 3.6 if inflow is in L/s (unit not confirmed) |
| `src/data.py` | `LIMITS`, `FROZEN_MIN` (cleaning rules) |
| `src/states.py` | map size, number of states `K` |

## Safety note

The engine only gives advice and never writes to the plant. The demo OPC UA server has no encryption or login;
a real plant connection must be read-only and use certificates (Basic256Sha256) and a user account.
