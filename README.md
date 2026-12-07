# Paddy variety classifier — proof of concept (CRISP-DM Phase 6)

**Live app:** https://paddy-variety-poc.streamlit.app/  
**Repository:** https://github.com/Lyz7777/paddy-variety-poc

Streamlit app that serves the Phase 4 champion (Random Forest) of the project *"Clasificación de datos de cultivo de arroz"*
(Data Intelligence, Universidad del Cauca · Liz Yurany Castiblanco Sierra · Yeimy Damarys Joaqui Joaqui).

> **Not a planting recommender.** Test balanced accuracy 0.370 (95% CI 0.325–0.415) vs. 0.333 by chance, permutation
> p = 0.061. The app deploys the full pipeline as a transparent proof of concept and shows the model's uncertainty.

## What is in this repository

| Path | Purpose |
|---|---|
| `app.py` | Streamlit app: single prediction, prediction map (144 plots), data exploration, batch scoring, model performance, monitoring, about |
| `paddy_utils.py` | `round_hectares`, input validation, prediction, SHA-256 check, drift (PSI) |
| `model/paddy_rf_v1.joblib` | Champion pipeline re-exported in Phase 6 (same fitted trees, no notebook dependency) |
| `model/model_card.json` | Version, SHA-256, metrics, intended use, monitoring references and thresholds |
| `data/test_set.csv` | Test partition (420 plots) used to recompute metrics live |
| `data/sample_batch.csv` | Example batch (18 valid + 2 invalid rows) |
| `data/explore.csv` | Inputs, variety and the two post-harvest leakage columns per hectare, for the data-exploration tab |
| `score_batch.py` | Command-line batch scoring: `python score_batch.py in.csv out.csv` |
| `tests/test_smoke.py` | Integrity, clean-process loading, validation, reproduces the Phase 4 test score |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_smoke.py
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder's contents to a public GitHub repository (branch `main`).
2. Go to https://share.streamlit.io → **Create app** → choose the repo, branch `main`, main file `app.py`.
3. **Advanced settings → Python 3.13** (the model was trained with scikit-learn 1.9.1 on Python 3.13).
4. **Deploy.** At start-up the app checks the model's SHA-256 against `model_card.json` and refuses to serve on mismatch.

## Input contract

| Field | Type | Allowed values |
|---|---|---|
| `hectares` | integer | 1–6 |
| `agriblock` | text | Chinnasalem, Cuddalore, Kallakurichi, Kurinjipadi, Panruti, Sankarapuram |
| `soil_type` | text | alluvial, clay |
| `nursery` | text | dry, wet |

Output: probability for `CO_43`, `delux ponni`, `ponmani`, the most likely variety and its probability.

Data: Paddy Dataset, UCI ML Repository (id 1186), CC BY 4.0.
