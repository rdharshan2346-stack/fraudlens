# PaySim Fraud Detection

Fraud detection pipeline built on the [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1)
synthetic mobile-money transaction log (`paysim/PS_20174392719_1491204439457_log.csv`, 6.36M rows,
~0.13% fraud). Covers data loading, feature engineering, model training/comparison, SHAP
explainability, a FastAPI service, a React app and a Streamlit dashboard.

The app shows two scores for each transaction: one from a model that **uses balances** (which give
the answer away in this dataset) and one from a model with **no balances**, which is the honest one
and is weak.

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
- **`src/history.py`** — past-only history/graph features on the full log, then a 20% sample.
- **`src/final.py`** — three feature sets, three models, time split and 5-fold CV.
- **`src/account_features.py`** — past-only account features, defined once for training and for
  serving, and the SQLite store the API reads them from.
- **`src/model_c.py`** — the second round on the no-balance model: tuning, one test run, calibration.
- **`src/scoring_c.py`** — serves the no-balance model.
- **`src/explain.py`** — SHAP summary/bar plots for the best model.
- **`src/scoring.py`** — shared fraud-scoring logic (feature building + prediction + SHAP reasons)
  used by both the API and the dashboard.
- **`api/main.py`** — FastAPI service: scoring, history and CSV upload.
- **`frontend/`** — React app (see [`frontend/README.md`](frontend/README.md)).
- **`app.py`** — Streamlit dashboard with a risk gauge and sample-transaction buttons.
- **`explore.ipynb`** — EDA notebook with three key findings (see below).

## How to run

```bash
# 1. Install dependencies (already done in .venv/ in this repo)
pip install -r requirements.txt

# 2. Evaluation in the Results section (never touches the API's model)
python -m src.history                     # builds data/sample.pkl from the full CSV
python -m src.final --set C --model xgboost   # repeat for sets A/B/C and each model
python -m src.final --collect             # needs all nine runs; writes results/final.csv

# 2b. Set up the "no balances" model (see "No-balance model" below)
python -m src.account_features
python -m src.model_c build

# 2c. Rebuild the "uses balances" model. This OVERWRITES models/best_model.joblib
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

# 6. Run the API and React frontend together (Windows)
.\start.bat

# 7. Run the tests (needs models/best_model.joblib; never touches data/history.db).
#    Tests of the no-balance model are skipped if it has not been set up.
python -m pytest
```

### No-balance model

The model file and account store are built locally and are not in git.

```bash
python -m src.account_features   # data/account_history.db (about 560 MB) and data/sample_v2.pkl
python -m src.model_c build      # models/model_c_v2.joblib, from the choice in results/
```

`build` reproduces the evaluated model exactly and never loads test rows. To redo the choice itself,
run `python -m src.model_c tune` (30 settings, train and validation only) and then
`python -m src.model_c final`, which evaluates the test period once and refuses to run again while
`results/model_c_test.csv` exists. Without these files the app still works and says that the
"no balances" score is not set up.

## API

| endpoint | what it does |
|---|---|
| `GET /health` | status, model name and `no_balances_ready` |
| `POST /predict` | score one transaction with both models, return each one's top three reasons, and save the check |
| `GET /history?limit=&offset=` | saved checks, newest first (`limit` up to 500) |
| `DELETE /history` | delete every saved check |
| `POST /upload` | score a CSV (multipart field `file`); returns counts, riskiest rows, bad rows and a results CSV |

- **Two scores:** `fraud_probability`, `risk_label`, `model_used` and `top_features` belong to the
  model that uses balances. `no_balances` holds the other one (`risk_score`, `risk_label`,
  `threshold`, `top_features` with each feature's value, and how much history was found), or `null`
  with `no_balances_error`.
- **Account history:** read from `data/account_history.db`, opened read-only, using only hours
  before the transaction's `step`. It comes from the PaySim log; checks made in the app are never
  added. Set `FRAUD_ACCOUNT_DB` to use another file.
- **Validation:** money fields must be finite, from 0 to 1 trillion; `step` 1-744; `type` one of the
  five PaySim types; account IDs 1-64 characters. Anything else gets a 422 naming the field. A
  payment larger than the balance is **not** rejected, because PaySim has legitimate rows like that.
- **History:** single checks are saved in `data/history.db` (SQLite, git-ignored); uploaded rows are
  not. Set `FRAUD_HISTORY_DB` to use another file.
- **Upload:** PaySim column names on the first line, extra columns ignored, one row per line, at most
  10,000 rows and 5 MB. Bad rows are listed by line number and the rest are still scored. Uploads
  are scored by the model that **uses balances** only.
- **Access:** there is **no login**. The API listens on 127.0.0.1 and accepts only that host name.
  If you expose the frontend with `npm run dev -- --host`, anyone on your network can read and
  delete the history.

## Results

### Which number to believe

PaySim cancels transactions it detects as fraud, so `oldbalanceOrg`, `newbalanceOrig`,
`oldbalanceDest`, `newbalanceDest` and anything derived from them can give the label away. Only
**set C** avoids them.

| set | features |
|---|---|
| A | everything |
| B | A without the calculated `errorBalanceOrig`, `errorBalanceDest`, `accountEmptied` (raw balances stay) |
| C | **no balance information**: amount, type, hour of day, merchant flag, account history |

**Set C is weak.** The model the app now serves (second round, below) catches 288 of 858 frauds
(34%) in the latest period, with 97 false alarms (75% precision).

### Second round on set C

Four past-only features were added (receiver's payments and total in the last 24 hours, and the
amount compared with the receiver's past average and largest), checked against brute force
(`python -m src.check_account_features`), and XGBoost was tuned on 30 settings. The setting with the
best validation PR-AUC was kept only if it beat the old model on validation **and** on four
expanding-window time folds inside train + validation. The test period was then run once.

| | old | new |
|---|---|---|
| PR-AUC, validation | 0.277 | 0.411 |
| PR-AUC, time folds (mean ± std) | 0.300 ± 0.043 | 0.387 ± 0.038 |
| PR-AUC, test | 0.457 | 0.514 |
| precision, test | 0.800 | 0.748 |
| recall, test | 0.266 | 0.336 |
| F1, test | 0.399 | 0.463 |
| frauds caught / missed | 228 / 630 | 288 / 570 |
| false alarms | 57 | 97 |

- **Tuning did almost all of it.** The old features with the new settings reach 0.403 on validation
  and 0.380 on the folds; the new features add only about 0.008. On their own, with the old
  settings, they did not help on the folds (0.298 against 0.300).
- Chosen: 600 trees, depth 10, learning rate 0.02, `reg_lambda` 20, `colsample_bytree` 0.6 and no
  extra weight on frauds. Threshold 0.33, from validation.
- **Calibration did not hold.** Isotonic calibration fitted on validation predicts only 48% as many
  frauds as the test period had. Scores between 1% and 10% came true 14% of the time, not 3%. The
  app therefore shows the raw model output as a **risk score**, not a probability.
- The new features ignore balances, so they are available to a bank before a payment settles.

Details: [`results/model_c_selection.csv`](results/model_c_selection.csv),
[`model_c_tuning.csv`](results/model_c_tuning.csv), [`model_c_test.csv`](results/model_c_test.csv)
and [`model_c_reliability.csv`](results/model_c_reliability.csv). The tables below are round one.

### Method (round one)

- **History features** (`src/history.py`): for sender and receiver, past count, past total amount,
  hours since last transaction and distinct past counterparties, plus past count of the same
  sender-receiver pair. Computed on all 6.36M rows from strictly earlier `step`s, then sampled
  (stratified 20%). Checked against a brute-force version (`python -m src.check_history`).
- **Time split:** train on steps 1-282 (769,576 rows, 627 frauds), validate on 283-355 (252,475
  rows, 158 frauds), test on 356-743 (250,473 rows, 858 frauds).
- SMOTE (random forest) and scaling are fit on training data only. Thresholds maximise F1 on
  validation data. The best set C model was chosen by validation PR-AUC.
- **5-fold CV** covers the train + validation periods only (the test period stays untouched). Each
  fold picks its threshold on a slice of its own training part.
- `hour_of_day` replaces raw `step`, which a time split would push outside its training range.
- Hyperparameters are fixed, not tuned. Random forest: 100 trees, `min_samples_leaf=5`.

### Time-split results (test = latest period)

| set | model | val PR-AUC | test PR-AUC | precision | recall | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| A | logistic regression | 0.991 | 0.988 | 0.994 | 0.830 | 0.905 | 712 | 4 | 146 | 249,611 |
| A | random forest | 1.000 | 1.000 | 1.000 | 0.991 | 0.995 | 850 | 0 | 8 | 249,615 |
| A | XGBoost | 1.000 | 1.000 | 1.000 | 0.988 | 0.994 | 848 | 0 | 10 | 249,615 |
| B | logistic regression | 0.610 | 0.769 | 0.976 | 0.417 | 0.585 | 358 | 9 | 500 | 249,606 |
| B | random forest | 0.908 | 0.917 | 0.961 | 0.776 | 0.859 | 666 | 27 | 192 | 249,588 |
| B | XGBoost | 0.941 | 0.937 | 0.996 | 0.773 | 0.870 | 663 | 3 | 195 | 249,612 |
| C | logistic regression | 0.058 | 0.124 | 0.198 | 0.216 | 0.206 | 185 | 751 | 673 | 248,864 |
| C | random forest | 0.269 | 0.371 | 0.793 | 0.112 | 0.196 | 96 | 25 | 762 | 249,590 |
| C | XGBoost | 0.277 | 0.457 | 0.800 | 0.266 | 0.399 | 228 | 57 | 630 | 249,558 |

### 5-fold cross-validation (mean ± std)

| set | model | PR-AUC | precision | recall | F1 |
|---|---|---|---|---|---|
| A | logistic regression | 0.804 ± 0.159 | 0.906 ± 0.044 | 0.690 ± 0.240 | 0.769 ± 0.166 |
| A | random forest | 0.995 ± 0.006 | 0.996 ± 0.004 | 0.980 ± 0.011 | 0.988 ± 0.004 |
| A | XGBoost | 0.995 ± 0.006 | 1.000 ± 0.000 | 0.987 ± 0.013 | 0.994 ± 0.006 |
| B | logistic regression | 0.469 ± 0.057 | 0.625 ± 0.138 | 0.363 ± 0.077 | 0.447 ± 0.045 |
| B | random forest | 0.854 ± 0.035 | 0.946 ± 0.033 | 0.750 ± 0.039 | 0.836 ± 0.032 |
| B | XGBoost | 0.871 ± 0.038 | 0.933 ± 0.020 | 0.773 ± 0.053 | 0.845 ± 0.037 |
| C | logistic regression | 0.047 ± 0.019 | 0.131 ± 0.041 | 0.087 ± 0.012 | 0.103 ± 0.018 |
| C | random forest | 0.236 ± 0.051 | 0.439 ± 0.112 | 0.246 ± 0.045 | 0.314 ± 0.062 |
| C | XGBoost | 0.358 ± 0.063 | 0.518 ± 0.037 | 0.359 ± 0.082 | 0.418 ± 0.053 |

CV shuffles rows across time, and the test period has about 5x the validation fraud rate (0.34% vs
0.06%), so CV, validation and test numbers are not directly comparable. PR-AUC and precision both
rise with the fraud rate. Confusion counts for every row are in
[`results/final.csv`](results/final.csv).

### What set C relied on (round one)

Share of mean |SHAP| on validation data: CASH_OUT type 20%, merchant flag 19%, amount 17%, receiver
past count 9%, CASH_IN type 9%, hour of day 8%, receiver past amount 8%. Sender history is nearly
useless: only 0.15% of rows have a sender seen before (receivers: 56%).

### Serving

The "uses balances" score comes from the **earlier random forest**, which uses post-transaction
balances and was trained on a random split (`python -m src.train`; numbers in
[`results/model_comparison.csv`](results/model_comparison.csv) and
[`results/ablation.csv`](results/ablation.csv), both superseded by the tables above). The "no
balances" score comes from `models/model_c_v2.joblib`.

The no-balance model gets the same features and scores in the API as in training, checked on real
PaySim rows (`tests/test_no_balances.py`). The random forest does not quite: training computed its
features from float32 money and the API uses exact values. On 600 real rows this moved 11 scores by
at most 0.04 and changed no label.

Latency of `POST /predict` with both models, 1000 sequential local requests after 20 warm-up calls:
**mean 62 ms, p95 73 ms** (with one model it was 38 ms and 40 ms).

### Limitations

- **PaySim is synthetic.** These scores say little about performance on real payments.
- **Balance features leak.** The "uses balances" score, the upload results and sets A and B look far
  better than anything achievable without balances. Do not quote them as real-world performance.
- **The no-balance model is weak.** On the latest period it misses two frauds in three (recall 34%)
  and one alert in four is a false alarm. It could order a review queue, not block payments.
- **Scores are not probabilities.** Calibration did not hold on the test period, where fraud was
  about five times as frequent as in validation.
- **Account history is only the PaySim log.** A made-up account has none, checks made in the app are
  not added, and a real system would need a store that is updated as payments arrive.
- **Simulator timing artifact.** In training data the fraud rate is 10% between 02:00 and 06:00 and
  0.05% between 10:00 and 18:00, because legitimate volume drops while fraud does not. The
  no-balance model benefits from this through `hour_of_day`.
- **One time split.** Only 158 validation frauds were used to choose among 30 settings, and both
  rounds were measured on the same test period. The second choice did not use it.

### EDA key findings (`explore.ipynb`)

1. **Fraud only happens in TRANSFER and CASH_OUT transactions** — PAYMENT, CASH_IN and DEBIT are
   always legitimate in this dataset.
2. **Fraud empties the sender's account to zero with (near) no balance discrepancy** — captured by
   `errorBalanceOrig` and `accountEmptied`.
3. **Fraud never targets a merchant account** (`destIsMerchant` is 0 for every fraud row).

## Notes and judgment calls

- `isFlaggedFraud` is excluded from the feature set: it's the simulator's own rule-based fraud flag,
  so using it as a feature would be label leakage.
- The older graph features (`src/graph_features.py`, used by the API model) carry negligible SHAP
  weight. `src/history.py` replaces them for the evaluation above.
- The Streamlit dashboard (`app.py`) shows only the model that uses balances.
- At API/dashboard inference time there's no historical graph for a single transaction, so graph
  features fall back to the same "unseen account" defaults used for test-time accounts the training
  graph never saw.
- Risk labels with balances: 0.7 or more is "high", 0.3 or more is "medium", else "low" — a judgment
  call, easy to retune in `src/scoring.py`. Without balances there are two labels, split at the
  model's own threshold.
