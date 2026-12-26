"""The second model in the API: same features and scores as the training pipeline,
history only from earlier hours, and nothing ever written to the history store."""
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from api import main
from src import model_c, scoring_c
from src.account_features import SAMPLE_V2_PATH, STORE_PATH, lookup, open_store
from src.check_account_features import check
from src.data import CSV_PATH, DTYPES
from src.features import build_features

INPUTS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
          "nameDest", "oldbalanceDest", "newbalanceDest"]
CSV_ROWS = 2_000_000  # the log is in time order, so these are all early (training) hours


@pytest.fixture(scope="module")
def real_rows():
    """Real PaySim rows twice: as the API gets them, and as training saw them."""
    for path in (CSV_PATH, SAMPLE_V2_PATH, STORE_PATH, scoring_c.MODEL_C_PATH):
        if not path.exists():
            pytest.skip(f"{path.name} is missing (see README, 'No-balance model')")
    raw = pd.read_csv(CSV_PATH, nrows=CSV_ROWS, usecols=INPUTS + ["isFraud"])
    training, *_ = model_c.load(SAMPLE_V2_PATH, with_test=False)
    keys = ["step", "nameOrig", "nameDest"]
    features = [c for c in model_c.NEW_COLUMNS if c != "amount"]
    both = raw.merge(training[keys + features], on=keys, how="inner", validate="one_to_one")
    seen = both["receiver_past_count"] > 0
    picked = pd.concat([
        both[both["isFraud"] == 1].head(25),
        both[seen].iloc[::5000].head(40),
        both[both["sender_past_count"] > 0].head(10),
        both[~seen].iloc[::20000].head(10),
    ]).drop_duplicates(keys)
    assert len(picked) >= 60 and (picked["receiver_past_count"] > 0).sum() >= 30
    return picked


@pytest.fixture(scope="module")
def scorer_c():
    if not (scoring_c.MODEL_C_PATH.exists() and STORE_PATH.exists()):
        pytest.skip("the no-balance model or its history store has not been built")
    return scoring_c.NoBalanceScorer()


def training_matrix(rows, columns):
    frame = rows.copy()
    frame["amount"] = frame["amount"].astype("float32")  # as in the training sample
    return frame[columns].astype("float32")


@pytest.mark.parametrize("seed", [0, 1])
def test_features_match_brute_force(seed, tmp_path):
    check(seed, tmp_path)


def test_serving_features_equal_training_features(real_rows, scorer_c):
    columns = scorer_c.feature_columns
    expected = training_matrix(real_rows, columns)
    with closing(open_store(STORE_PATH)) as conn:
        served = pd.concat([scorer_c.build_feature_row(t, conn) for t in real_rows[INPUTS].to_dict("records")])
    np.testing.assert_array_equal(served.to_numpy(), expected.to_numpy())


def test_served_scores_and_labels_equal_the_models(real_rows, scorer_c):
    columns = scorer_c.feature_columns
    probability = scorer_c.model.predict_proba(training_matrix(real_rows, columns))[:, 1]
    results = [scorer_c.score(t) for t in real_rows[INPUTS].to_dict("records")]
    labels = [r["risk_label"] for r in results]
    assert labels == ["high" if p >= scorer_c.threshold else "low" for p in probability]
    np.testing.assert_allclose([r["risk_score"] for r in results], probability, rtol=1e-6)
    assert all(r["threshold"] == scorer_c.threshold for r in results)


def test_balances_do_not_change_the_no_balance_score(client, txn, scorer_c):
    first = client.post("/predict", json=txn).json()
    other = client.post("/predict", json={**txn, "oldbalanceOrg": 9e6, "newbalanceOrig": 5e6,
                                          "oldbalanceDest": 7.0, "newbalanceDest": 0.0}).json()
    assert first["no_balances"] == other["no_balances"]
    assert first["no_balances_error"] is None


def test_first_model_matches_its_training_pipeline_on_real_rows():
    """Training computed features from float32 money, the API from exact values, so a
    few scores differ slightly. The graph columns are fixed at the API's defaults here:
    one transaction has no network to measure."""
    if not CSV_PATH.exists():
        pytest.skip("the PaySim CSV is missing")
    raw = pd.read_csv(CSV_PATH, nrows=100_000)
    typed = pd.read_csv(CSV_PATH, nrows=100_000, dtype=DTYPES)
    pick = np.r_[np.flatnonzero(raw["isFraud"] == 1)[:40], np.arange(0, 100_000, 1000)]
    training = build_features(typed.iloc[pick].copy())
    training[["senderDegree", "receiverDegree", "repeatLinkCount"]] = [0, 0, 1]
    training = training.reindex(columns=main.scorer.feature_columns, fill_value=0)
    served = pd.concat([main.scorer.build_feature_row(t) for t in raw.iloc[pick][INPUTS].to_dict("records")])
    np.testing.assert_allclose(served.to_numpy("float64"), training.to_numpy("float64"), rtol=1e-6, atol=2)
    difference = np.abs(main.scorer.model.predict_proba(served)[:, 1] - main.scorer.model.predict_proba(training)[:, 1])
    assert difference.max() <= 0.05


def test_history_uses_only_earlier_hours(scorer_c, real_rows):
    row = real_rows[real_rows["receiver_past_count"] > 0].iloc[0]
    with closing(open_store(STORE_PATH)) as conn:
        times = lookup(conn, 744, "nobody", row["nameDest"], 1.0)["receiver_past_count"]
        first_hour = conn.execute("SELECT MIN(step) FROM received WHERE account = ?", (row["nameDest"],)).fetchone()[0]
        assert lookup(conn, first_hour, "nobody", row["nameDest"], 1.0)["receiver_past_count"] == 0
        assert lookup(conn, first_hour + 1, "nobody", row["nameDest"], 1.0)["receiver_past_count"] > 0
    assert times > 0


def test_checks_are_never_added_to_the_account_store(client, txn, scorer_c):
    before = (STORE_PATH.stat().st_mtime_ns, STORE_PATH.stat().st_size)
    later = {**txn, "step": 700, "nameOrig": "C-never-seen", "nameDest": "C-also-new"}
    client.post("/predict", json={**later, "step": 1})
    result = client.post("/predict", json=later).json()["no_balances"]
    assert (result["sender_history"], result["receiver_history"]) == (0, 0)
    assert (STORE_PATH.stat().st_mtime_ns, STORE_PATH.stat().st_size) == before
    with closing(open_store(STORE_PATH)) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM sent")


def test_both_scores_are_saved_in_history(client, txn, scorer_c):
    answer = client.post("/predict", json=txn).json()
    item = client.get("/history").json()["items"][0]
    assert item["no_balances"] == answer["no_balances"]
    assert item["fraud_probability"] == answer["fraud_probability"]


def test_missing_store_leaves_the_first_model_working(client, txn, tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_ACCOUNT_DB", str(tmp_path / "missing.db"))
    response = client.post("/predict", json=txn)
    assert response.status_code == 200
    body = response.json()
    assert body["risk_label"] == "high" and body["no_balances"] is None and body["no_balances_error"]
    assert client.get("/health").json()["no_balances_ready"] is False
    assert not (tmp_path / "missing.db").exists()


OLD_SCHEMA = """CREATE TABLE checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, txn TEXT NOT NULL,
    fraud_probability REAL NOT NULL, risk_label TEXT NOT NULL, model_used TEXT NOT NULL,
    top_features TEXT NOT NULL)"""


def test_history_database_from_before_the_second_model_still_works(client, txn, temp_db):
    with closing(sqlite3.connect(temp_db)) as conn, conn:
        conn.execute(OLD_SCHEMA)
        conn.execute(
            "INSERT INTO checks (created_at, txn, fraud_probability, risk_label, model_used, top_features) "
            "VALUES ('2026-01-01T00:00:00+00:00', ?, 0.5, 'medium', 'random_forest', '[]')",
            (pd.Series(txn).to_json(),),
        )
        assert "no_balances" not in {c[1] for c in conn.execute("PRAGMA table_info(checks)")}
    old = client.get("/history").json()["items"][0]
    assert old["no_balances"] is None and old["risk_label"] == "medium"
    client.post("/predict", json=txn)
    assert client.get("/history").json()["total"] == 2
