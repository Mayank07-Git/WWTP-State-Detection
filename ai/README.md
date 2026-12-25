# AI part

Four AI parts, built on one row per aeration cycle or 10-minute steps, and compared with the SOM.
Everything is explained in [AI.md](AI.md). This folder works alone and changes nothing in `src/`.

| Script | What it does |
|---|---|
| `combine_data.py`, `clean_data.py`, `cycle_table.py` | prepare the data (run these three first, in this order) |
| `ai_early_warning.py` | warns before an ammonium peak is in the tank |
| `ai_autoencoder.py` | learns the normal aeration cycle and finds faults by itself |
| `ai_plant_model.py` | learns how the plant reacts, for "what if we aerate differently?" |
| `ai_states.py` | finds plant states: SOM, SOM on PCA scores, K-means and DBSCAN compared |

It continues two open points of `docs/PROJECT_NOTES.md`, section 5.6: finding sensor faults, and early peak-load detection.

## Run it

1. Put all 43 CSV files of the professor's data into `data/raw/` in the main folder of the project (never into Git).
2. Stay in the main folder and run one line at a time:

```
python -m pip install --user -r requirements.txt -r ai/requirements.txt
python ai/combine_data.py
python ai/clean_data.py
python ai/cycle_table.py
python ai/ai_early_warning.py
python ai/ai_autoencoder.py
python ai/ai_plant_model.py
python ai/ai_states.py
python -m pytest ai
```

Tables go to `data/processed`, pictures to `data/figures`.
