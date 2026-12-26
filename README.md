# PaySim Fraud Detection

Fraud detection pipeline built on the [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1)
synthetic mobile-money transaction log (`paysim/PS_20174392719_1491204439457_log.csv`, 6.36M rows,
~0.13% fraud). Covers data loading, feature engineering, model training/comparison, SHAP
explainability, a FastAPI scoring endpoint and a Streamlit dashboard.

To keep everything fast on a laptop, all experiments run on a **stratified 20% sample** of the raw
CSV (`src/data.py`), which preserves the original fraud rate.

## What it does

- **`src/data.py`** — chunked, stratified loading of the CSV, cleaning, and a stratified train/test split.
- **`src/features.py`** — balance-error features, account-emptied flag, merchant-destination flag,
  one-hot transaction type.
- **`src/graph_features.py`** — sender/receiver degree and repeat-link counts from a networkx
  transaction graph, fit on the training split only to avoid leakage.
- **`src/train.py`** — trains and compares logistic regression (class weights), random forest
  (SMOTE) and XGBoost (`scale_pos_weight`); saves metrics, PR-curve and confusion-matrix plots, and
  the best model.
- **`src/explain.py`** — SHAP summary/bar plots for the best model.
- **`src/scoring.py`** — shared fraud-scoring logic (feature building + prediction + SHAP reasons)
  used by both the API and the dashboard.
- **`api/main.py`** — FastAPI `POST /predict` endpoint.
- **`app.py`** — Streamlit dashboard with a risk gauge and sample-transaction buttons.
- **`explore.ipynb`** — EDA notebook with three key findings (see below).

## How to run

```bash
# 1. Install dependencies (already done in .venv/ in this repo)
pip install -r requirements.txt

# 2. Train and compare models (writes results/ and models/best_model.joblib)
python -m src.train

# 3. Generate SHAP explainability plots
python -m src.explain

# 4. Run the API
uvicorn api.main:app --reload
# then POST to http://127.0.0.1:8000/predict, e.g.:
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "step": 1, "type": "TRANSFER", "amount": 181.0,
  "nameOrig": "C1231006815", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
  "nameDest": "C1666544295", "oldbalanceDest": 0.0, "newbalanceDest": 0.0
}'

# 5. Run the dashboard
streamlit run app.py
```

## Results

Trained on an 80/20 stratified split of the 20% sample. Split sizes: **1,018,019 train / 254,505
test rows; the test set holds 329 frauds (0.129%, same rate as train)**. SMOTE lives inside an
imbalanced-learn pipeline (so it only resamples during `fit`) and class weights only affect fitting;
the test split is never resampled, reweighted, or used to pick thresholds. Ranked by PR-AUC (the
right metric at ~0.13% fraud, not accuracy or ROC-AUC):

| model | precision | recall | f1 | pr_auc |
|---|---|---|---|---|
| **random_forest** (SMOTE) | 1.000 | 0.994 | 0.997 | **0.9967** |
| xgboost (`scale_pos_weight`) | 1.000 | 0.994 | 0.997 | 0.9944 |
| logistic_regression (scaled, class weights, tuned threshold) | 0.766 | 0.906 | 0.830 | 0.8957 |

The random forest is the saved `models/best_model.joblib`. Full numbers:
[`results/model_comparison.csv`](results/model_comparison.csv).

**Logistic regression baseline.** The first version flagged nearly everything (precision 0.003).
It now uses a signed-log1p transform + `StandardScaler`, class weights (no SMOTE), and the
F1-maximising threshold chosen on a stratified validation split of the *training* data. It also
drops the graph features: those are computed in-sample for training rows but out-of-sample for test
rows, a shift that made the linear model flag ~19% of test rows (the tree models are unaffected).

### Ablation: without the balance features

`errorBalanceOrig`, `errorBalanceDest` and `accountEmptied` encode PaySim's balance-conservation
invariant. Retraining without them (no other feature is derived from them), same split
([`results/ablation.csv`](results/ablation.csv)):

| scenario | model | precision | recall | f1 | pr_auc |
|---|---|---|---|---|---|
| full | random_forest | 1.000 | 0.994 | 0.997 | 0.9967 |
| full | xgboost | 1.000 | 0.994 | 0.997 | 0.9944 |
| full | logistic_regression | 0.766 | 0.906 | 0.830 | 0.8957 |
| no balance features | random_forest | 0.674 | 0.924 | 0.779 | 0.9267 |
| no balance features | xgboost | 0.496 | 0.967 | 0.656 | 0.9490 |
| no balance features | logistic_regression | 0.725 | 0.456 | 0.560 | 0.5279 |
| no balance + graph features | random_forest | 0.706 | 0.897 | 0.790 | 0.9269 |
| no balance + graph features | xgboost | 0.478 | 0.967 | 0.640 | 0.9485 |
| no balance + graph features | logistic_regression | 0.725 | 0.456 | 0.560 | 0.5279 |

Removing the balance features costs random forest ~0.07 PR-AUC and drops precision from 1.00 to
~0.67 (XGBoost: ~0.05 PR-AUC; LR: ~0.37). Adding graph features back changes PR-AUC by +0.0002
(random forest), -0.0005 (XGBoost) and 0 (LR, which ignores them): effectively nothing.

### Serving latency

`POST /predict` (random forest + top-3 SHAP), 1000 sequential HTTP requests to a local uvicorn
server after 20 warm-up calls: **mean 38.3 ms, p95 39.7 ms** (p50 38.2 ms, max 103 ms). Single
process, one request at a time; most of the time is the per-request SHAP computation.

### Limitations

- **PaySim is synthetic.** Fraud patterns come from the simulator's rules, not real criminals, so
  these scores say little about real-world performance.
- **Balance features can leak the label.** The ~0.997 F1 comes largely from the simulator's
  balance bookkeeping that fraudulent transactions break. A real system would not see a clean
  invariant like that, and the ablation shows the honest, harder-signal numbers are far lower
  (PR-AUC ~0.93-0.95, precision 0.5-0.7).
- Results come from a single split of a 20% sample (329 test frauds), with no confidence
  intervals; small differences (e.g. between the two tree models) are not significant.
- Graph features are fit on the training split only and fall back to "unseen account" defaults at
  inference time.

### EDA key findings (`explore.ipynb`)

1. **Fraud only happens in TRANSFER and CASH_OUT transactions** — PAYMENT, CASH_IN and DEBIT are
   always legitimate in this dataset.
2. **Fraud empties the sender's account to zero with (near) no balance discrepancy** — captured by
   `errorBalanceOrig` and `accountEmptied`.
3. **Fraud never targets a merchant account** (`destIsMerchant` is 0 for every fraud row).

## Notes and judgment calls

- `isFlaggedFraud` is excluded from the feature set: it's the simulator's own rule-based fraud flag,
  so using it as a feature would be label leakage.
- Graph features (`senderDegree`, `receiverDegree`, `repeatLinkCount`) carry negligible SHAP weight —
  PaySim mints near-unique account IDs per transaction, so repeat-pair/degree structure barely
  appears in this dataset. The code is kept since it's a legitimate feature class for datasets with
  real repeat-player structure.
- At API/dashboard inference time there's no historical graph for a single transaction, so graph
  features fall back to the same "unseen account" defaults used for test-time accounts the training
  graph never saw.
- Risk labels: probability >= 0.7 is "high", >= 0.3 is "medium", else "low" — a judgment call, easy
  to retune in `src/scoring.py`.
