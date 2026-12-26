"""The smaller history store: same features for the log's own rows and for new
payments to people; only what a once-seen merchant or sender adds is lost."""
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from src.account_features import add_account_features, build_store, lookup, open_store
from src.scoring_c import MODEL_C_PATH, NoBalanceScorer
from src.slim_store import slim


def synthetic_log():
    rng = np.random.default_rng(7)
    n = 400
    log = pd.DataFrame({
        "step": rng.integers(1, 80, n).astype("int32"),
        "nameOrig": rng.choice([f"C{i}" for i in range(12)], n),
        "nameDest": rng.choice([f"C{i}" for i in range(100, 108)], n),
        "amount": rng.integers(1, 1_000_000, n) / 100,
    })
    once = pd.DataFrame({  # one sender, one person and one merchant, each seen a single time
        "step": np.array([10, 11], "int32"), "nameOrig": ["C-once-sender", "C0"],
        "nameDest": ["M-once-shop", "C-once-person"], "amount": [50.0, 75.0],
    })
    return pd.concat([log, once], ignore_index=True)


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    folder = tmp_path_factory.mktemp("slim")
    log = synthetic_log()
    build_store(log, folder / "full.db")
    counts = slim(folder / "full.db", folder / "small.db")
    with closing(open_store(folder / "full.db")) as full, closing(open_store(folder / "small.db")) as small:
        yield log, full, small, counts


def test_only_once_seen_merchants_and_senders_are_dropped(stores):
    log, _, _, counts = stores
    assert counts["received"] == (len(log) - 1, len(log))  # the once-paid shop
    assert counts["sent"] == (len(log) - 1, len(log))  # the once-only sender


def test_rows_of_the_log_get_the_same_features(stores):
    log, full, small, _ = stores
    for row in log.itertuples():
        args = (int(row.step), row.nameOrig, row.nameDest, row.amount)
        assert lookup(small, *args) == lookup(full, *args)


def test_new_payment_to_a_person_is_the_same(stores):
    _, full, small, _ = stores
    args = (700, "C-new", "C-once-person", 10.0)
    assert lookup(small, *args) == lookup(full, *args)
    assert lookup(small, *args)["receiver_past_count"] == 1


def test_what_is_lost(stores):
    _, full, small, _ = stores
    assert lookup(full, 700, "C-new", "M-once-shop", 10.0)["receiver_past_count"] == 1
    assert lookup(small, 700, "C-new", "M-once-shop", 10.0)["receiver_past_count"] == 0
    assert lookup(full, 700, "C-once-sender", "C100", 10.0)["sender_past_count"] == 1
    assert lookup(small, 700, "C-once-sender", "C100", 10.0)["sender_past_count"] == 0


def test_model_never_uses_sender_history():
    """Why dropping once-only senders cannot change a score. If a retrained model
    starts using these features, the small store has to keep every sender."""
    if not MODEL_C_PATH.exists():
        pytest.skip("the no-balance model has not been built")
    used = NoBalanceScorer().model.get_booster().get_score(importance_type="weight")
    assert not [c for c in used if c.startswith("sender_") or c == "pair_past_count"]
