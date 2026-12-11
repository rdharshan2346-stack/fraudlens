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

Trained on an 80/20 stratified split of the 20% sample (1,018,019 train / 254,505 test rows), ranked
by PR-AUC (the right metric here — not accuracy or ROC-AUC — since fraud is only ~0.13% of
transactions):

| model | precision | recall | f1 | pr_auc | train_seconds |
|---|---|---|---|---|---|
| **random_forest** | 1.000 | 0.994 | 0.997 | **0.9967** | 115.4 |
| xgboost | 1.000 | 0.994 | 0.997 | 0.9944 | 16.3 |
| logistic_regression | 0.003 | 1.000 | 0.006 | 0.6208 | 5.0 |

**Random forest** (with SMOTE oversampling) wins on PR-AUC and is the saved `models/best_model.joblib`.
Both tree models reach near-perfect precision/recall because of the `errorBalanceOrig` /
`accountEmptied` engineered features (PaySim conserves account balances except exactly when fraud
breaks that invariant — see `results/shap_bar.png`). Logistic regression is a weak baseline here:
`class_weight="balanced"` pushes its decision boundary so far that it flags almost everything as
fraud (100% recall, 0.3% precision), since a linear model can't capture the balance-error signal as
cleanly as a tree can.

Full numbers: [`results/model_comparison.csv`](results/model_comparison.csv). Plots:
[`results/pr_curve.png`](results/pr_curve.png),
[`results/confusion_matrix_random_forest.png`](results/confusion_matrix_random_forest.png),
[`results/shap_summary.png`](results/shap_summary.png),
[`results/shap_bar.png`](results/shap_bar.png).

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
