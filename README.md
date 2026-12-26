# FraudLens

**Live demo: <https://fraudlens-q5of.onrender.com>**  
The first visit can take about a minute (the free server sleeps), and all the data is synthetic (PaySim).

Fraud screening for mobile-money payments, built on the PaySim simulated transaction log. Two models
score each payment side by side, SHAP explains both, and a FastAPI service and React app tie it
together. The web app calls itself *Fraud Desk*.

**The point of the project:** PaySim cancels the transactions it detects as fraud, so its balance
columns give the answer away. A model that reads them looks almost perfect. FraudLens shows that
score next to one from a model that never sees balances, which is honest and much weaker.

## Results

The latest period of the data, which neither column trained on: 250,473 payments, 858 of them fraud.

| | every column (leaky) | no balance information (honest) |
|---|---|---|
| frauds caught | 850 of 858 | **288 of 858** |
| false alarms | 0 | **97** |
| precision / recall | 1.00 / 0.99 | **0.75 / 0.34** |
| PR-AUC | 1.000 | **0.514** |

**Without balances it misses two frauds in three.** It could order a review queue; it should not
block payments.

The data is split by time (train, then validate, then test). Thresholds come from validation data,
and the no-balance model was chosen before its test run. The leaky column is a random forest; the
honest one is the tuned XGBoost that the app serves. The app's "uses balances" score comes from an older random
forest tested on a random split, so it is not the model in the left column. Method, all tables and
calibration: [`docs/evaluation.md`](docs/evaluation.md).

### Limitations

- **PaySim is synthetic.** These scores say little about performance on real payments.
- **Balance features leak.** The "uses balances" score and the upload results look far better than
  anything achievable without balances. Do not quote them as real-world performance.
- **The no-balance model is weak.** On the latest period it misses two frauds in three (recall 34%)
  and one alert in four is a false alarm. It could order a review queue, not block payments.
- **Scores are not probabilities.** Calibration did not hold on the test period, where fraud was
  about five times as frequent as in validation.
- **Account history is only the PaySim log.** A made-up account has none, checks made in the app are
  not added, and a real system would need a store that is updated as payments arrive.
- **The demo's smaller history store is not quite the full one.** It drops merchants paid once and
  senders who sent once. In 5,000 new payments of each kind, only payments to a merchant already in
  the log scored differently: nearly all of them, by at most 0.04 points out of 100, with no change
  of flag. The count of a sender's earlier payments shown on screen can also be one lower.
- **Simulator timing artifact.** In training data the fraud rate is 10% between 02:00 and 06:00 and
  0.05% between 10:00 and 18:00, because legitimate volume drops while fraud does not. The
  no-balance model benefits from this through `hour_of_day`.
- **One time split.** Only 158 validation frauds were used to choose among 30 settings, and both
  rounds were measured on the same test period. The second choice did not use it.

## Screenshots

One payment, two answers. The balance model calls this PaySim fraud high risk; the model without
balances has no account history to go on and lets it through.

![Check screen with two risk scores and three reasons each](docs/screenshots/check.png)

Both scores are kept in History, and the Results page is built from the CSV files in `results/`.

![History screen showing both scores for each check](docs/screenshots/history.png)

![Results screen comparing the old and new no-balance model](docs/screenshots/results.png)

## What it does

- **Check one payment:** two risk scores, each with three reasons in plain English.
- **Upload a CSV** in PaySim format: up to 10,000 rows, scored by the balance model, with a download.
- **History** of single checks, stored in SQLite on your computer.
- **Account history** for the no-balance model, looked up from the PaySim log using only hours before
  the payment.

## Run it from a fresh clone

Tested on Windows 11 with Python 3.13 and Node.js 24. You need Python 3.13, Node.js 22.12 or newer,
and about 2.5 GB of free disk.

**1. Get the code and install**

```powershell
git clone https://github.com/rdharshan2346-stack/fraudlens.git
cd fraudlens
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt   # about 4 minutes
```

**2. Get the PaySim data** (not included here: 470 MB). Download it from
[Kaggle: Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)
(free account), unzip it, create a folder called `paysim` in the project, and put the file there:

```
paysim\PS_20174392719_1491204439457_log.csv
```

**3. Build the models** (they are not stored in git)

```powershell
python -m src.train              # models/best_model.joblib, about 2 minutes
python -m src.account_features   # account history store (about 560 MB), about 90 seconds
python -m src.model_c build      # models/model_c_v2.joblib, about 20 seconds
```

`src.train` also rewrites the files in `results/` that describe that model; expect the timing column
to differ.

**4. Start it**

```powershell
.\start.bat
```

This starts the API and the web app and opens http://localhost:5173. It installs the web packages on
first run. On macOS or Linux (not tested), run `uvicorn api.main:app --port 8000` in one terminal and
`cd frontend && npm install && npm run dev` in another.

**Tests:** `python -m pytest` (needs steps 2 and 3; never touches your saved history).

### No-balance model

The last two commands of step 3 set up the "no balances" score. Without them the app still works and
says that score is not set up. `build` recreates the evaluated model from the recorded choice and
never loads test rows. To redo the choice itself, run `python -m src.model_c tune` (30 settings,
train and validation only) and then `python -m src.model_c final`, which evaluates the test period
once and refuses to run again while `results/model_c_test.csv` exists.

## Public demo mode

For a copy that strangers can use. It is **off by default**; the local app is not affected. The live
demo linked at the top runs in this mode.

```powershell
cd frontend; npm install; npm run build; cd ..
python -m src.slim_store                    # data/account_history_small.db, 186 MB instead of 556 MB
$env:FRAUD_DEMO = "1"
$env:FRAUD_ACCOUNT_DB = "data/account_history_small.db"
uvicorn api.site:app --port 8010            # then open http://127.0.0.1:8010
```

Those `$env:` settings last as long as the window, so close it afterwards, or `start.bat` run from it
will start in demo mode too.

In demo mode:

- the server saves no checks, and `GET` and `DELETE /history` answer 403;
- each visitor's history is kept in their own browser;
- uploads are limited to 1,000 rows and 512 KB;
- each visitor gets 30 checks and 3 uploads a minute, and everybody together 120 and 10.

`api.site` serves the built web app and the API together, and refuses to start unless
`FRAUD_DEMO=1`. On Render the host name and the visitor's address are picked up for you. On
another host, set `FRAUD_ALLOWED_HOSTS` to the public host name, and `FRAUD_PROXY_HOPS` to the
number of proxies in front, or every visitor shares one limit.
The limits are kept in memory, for one server process.

The smaller store keeps every person who was ever paid. It gives the same features for every row of
the PaySim log; `python -m src.compare_stores` compares scores on new payments and writes
[`results/store_comparison.csv`](results/store_comparison.csv).

### Deploying to Render's free tier

[`render.yaml`](render.yaml) describes one free web service. Its build step,
[`deploy/build.sh`](deploy/build.sh), installs [`requirements-deploy.txt`](requirements-deploy.txt),
downloads the two models and the smaller store from the GitHub release `demo-data-v1`, checks them
against the checksums in [`deploy/assets.json`](deploy/assets.json), and builds the web app.

1. Make the release files: `python -m src.slim_store`, then `python deploy/make_release.py`.
2. On GitHub, publish a release with the tag `demo-data-v1` and attach everything in `data/release/`.
3. If the repository is private, make a fine-grained token that can only read its contents.
4. In Render, choose **New > Blueprint**, connect the repository, give the token as `GITHUB_TOKEN`
   if asked, and deploy.
5. Open the site once, check one transaction, and find `visitor check` in the logs. It should say
   `read from CF-Connecting-IP`, and "counted as" should be your own public address. An IPv6
   address is counted as its /64, so only the first four groups will match.

A push does not deploy; use **Manual Deploy**. The first three checks after each start write the
caller's address to the server log, for step 5.

Render puts Cloudflare in front of every service, and Cloudflare passes the caller's address in
`CF-Connecting-IP`, which the app believes only when Render's `RENDER=true` is set. Without a
usable value it counts the connection instead, so visitors share a limit and cannot fake their way
past it.

Tried on Linux limited to 512 MB and 0.1 CPU, on a laptop rather than on Render: the server answered
about 17 s after starting, its memory peaked at 242 MB, and a single check took about 0.3 s. Render
also needs time to wake a sleeping free service.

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
  delete the history. For anything public, use demo mode (above).

## Project layout

| path | what is in it |
|---|---|
| `src/data.py`, `features.py`, `graph_features.py`, `train.py` | loading, features and the balance model |
| `src/history.py`, `final.py` | the first evaluation round: three feature sets, three models |
| `src/account_features.py`, `model_c.py`, `scoring_c.py` | the no-balance model, from features to serving |
| `src/scoring.py`, `explain.py` | scoring with SHAP reasons, and SHAP plots |
| `src/slim_store.py`, `compare_stores.py` | the demo's smaller history store and its check |
| `api/` | FastAPI service: scoring, history, CSV upload, demo mode |
| `frontend/` | React app ([its README](frontend/README.md)) |
| `app.py` | a smaller Streamlit dashboard (`streamlit run app.py`, balance model only) |
| `explore.ipynb` | exploratory analysis |
| `tests/`, `results/`, `docs/` | tests, evaluation output, detail and screenshots |

## Data credit

PaySim is by Edgar Lopez-Rojas and co-authors (*PaySim: A financial mobile money simulator for fraud
detection*, 2016), published on [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) under
CC BY-SA 4.0. It is synthetic: no real people or payments.
