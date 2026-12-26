"""Account history features for the no-balance model: one definition for
training (vectorised, over the whole PaySim log) and serving (one transaction,
against a SQLite store built from that log).

Rules, identical on both sides:
  * "past" means a strictly earlier `step`; rows in the same hour never count;
  * "last 24 hours" means step-24 <= earlier step <= step-1;
  * amounts are added as whole cents, so sums are exact and do not depend on the
    order of addition (numpy and SQLite give identical bits);
  * only step, account ids and amounts are used: no balances, no labels.

`python -m src.account_features` builds data/sample_v2.pkl (training) and
data/account_history.db (serving).
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import CSV_PATH
from src.history import HISTORY_COLUMNS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_V2_PATH = DATA_DIR / "sample_v2.pkl"
STORE_PATH = DATA_DIR / "account_history.db"
WINDOW = 24

NEW_COLUMNS = ["receiver_count_24h", "receiver_amount_24h", "amount_vs_receiver_mean", "amount_vs_receiver_max"]
ACCOUNT_COLUMNS = HISTORY_COLUMNS + NEW_COLUMNS

# The raw totals both sides collect before turning them into features.
RAW = [
    "s_count", "s_cents", "s_since", "s_receivers",
    "r_count", "r_cents", "r_since", "r_senders", "r_count_24h", "r_cents_24h", "r_max_cents",
    "pair_count",
]


def to_cents(amount):
    return np.round(np.asarray(amount, "float64") * 100).astype("int64")


def derive(cents, raw):
    """Raw totals -> features. Works on arrays (training) and on 1-element arrays (serving)."""
    count = raw["r_count"]
    mean_cents = raw["r_cents"] / np.maximum(count, 1)
    out = {
        "sender_past_count": raw["s_count"],
        "sender_past_amount": raw["s_cents"] / 100,
        "sender_hours_since_last": raw["s_since"],
        "sender_past_receivers": raw["s_receivers"],
        "receiver_past_count": count,
        "receiver_past_amount": raw["r_cents"] / 100,
        "receiver_hours_since_last": raw["r_since"],
        "receiver_past_senders": raw["r_senders"],
        "pair_past_count": raw["pair_count"],
        "receiver_count_24h": raw["r_count_24h"],
        "receiver_amount_24h": raw["r_cents_24h"] / 100,
        # -1 when there is nothing to compare with
        "amount_vs_receiver_mean": np.where(mean_cents > 0, cents / np.where(mean_cents > 0, mean_cents, 1), -1.0),
        "amount_vs_receiver_max": np.where(raw["r_max_cents"] > 0, cents / np.maximum(raw["r_max_cents"], 1), -1.0),
    }
    return {name: np.asarray(out[name]).astype("float32") for name in ACCOUNT_COLUMNS}


def _past(key, step, cents):
    """Per row, over same-key rows at earlier steps: count, sum of cents, hours since the
    latest (-1 if none), count and sum within the last WINDOW steps, and the largest."""
    n = len(key)
    order = np.lexsort((step, key))
    k, s, c = key[order].astype("int64"), step[order].astype("int64"), cents[order]
    index = np.arange(n)
    new_key = np.r_[True, k[1:] != k[:-1]]
    new_block = new_key | np.r_[True, s[1:] != s[:-1]]
    key_start = np.maximum.accumulate(np.where(new_key, index, 0))
    block_start = np.maximum.accumulate(np.where(new_block, index, 0))
    has_past = block_start > key_start
    total = np.r_[0, np.cumsum(c, dtype="int64")]

    composite = k * 1000 + s  # steps stay below 1000 - WINDOW, so windows cannot cross keys
    window_start = np.searchsorted(composite, composite - WINDOW, side="left")
    running_max = pd.Series(c).groupby(k).cummax().to_numpy()
    before = np.maximum(block_start - 1, 0)

    result = [
        block_start - key_start,
        total[block_start] - total[key_start],
        np.where(has_past, s - s[before], -1),
        block_start - window_start,
        total[block_start] - total[window_start],
        np.where(has_past, running_max[before], 0),
    ]
    out = []
    for values in result:
        unsorted = np.empty(n, "int64")
        unsorted[order] = values
        out.append(unsorted)
    return out


def _first_links(pair, step):
    """1 on the earliest row of each sender-receiver pair, else 0."""
    order = np.lexsort((step, pair))
    flags = np.zeros(len(pair), "int64")
    flags[order[np.r_[True, pair[order][1:] != pair[order][:-1]]]] = 1
    return flags


def add_account_features(df):
    """Attach ACCOUNT_COLUMNS. `df` needs step, nameOrig, nameDest, amount and must be
    the complete log (or a complete synthetic log in tests), not a sample."""
    sender = pd.factorize(df["nameOrig"])[0].astype("int64")
    receiver = pd.factorize(df["nameDest"])[0].astype("int64")
    pair = pd.factorize(sender * (receiver.max() + 1) + receiver)[0]
    step = df["step"].to_numpy()
    cents = to_cents(df["amount"])
    links = _first_links(pair, step)

    raw = {}
    raw["s_count"], raw["s_cents"], raw["s_since"], *_ = _past(sender, step, cents)
    raw["r_count"], raw["r_cents"], raw["r_since"], raw["r_count_24h"], raw["r_cents_24h"], raw["r_max_cents"] = (
        _past(receiver, step, cents)
    )
    raw["pair_count"] = _past(pair, step, cents)[0]
    raw["s_receivers"] = _past(sender, step, links)[1]
    raw["r_senders"] = _past(receiver, step, links)[1]
    for name, values in derive(cents, raw).items():
        df[name] = values
    return df


def build_store(df, path=STORE_PATH):
    """Write step, ids and cents of every row, keyed for lookup by receiver and by sender."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".building")
    temporary.unlink(missing_ok=True)
    conn = sqlite3.connect(temporary)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    step = df["step"].to_numpy()
    cents = to_cents(df["amount"])
    for table, own, other in (("received", "nameDest", "nameOrig"), ("sent", "nameOrig", "nameDest")):
        conn.execute(
            f"CREATE TABLE {table} (account TEXT, step INTEGER, row INTEGER, other TEXT, cents INTEGER, "
            "PRIMARY KEY (account, step, row)) WITHOUT ROWID"
        )
        keys = df[own].to_numpy(dtype=object)
        others = df[other].to_numpy(dtype=object)
        order = np.lexsort((step, pd.factorize(keys, sort=True)[0]))  # insert in key order
        for start in range(0, len(order), 500_000):
            part = order[start:start + 500_000]
            conn.executemany(
                f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?)",
                zip(keys[part].tolist(), step[part].tolist(), part.tolist(), others[part].tolist(), cents[part].tolist()),
            )
    conn.commit()
    conn.close()
    temporary.replace(path)


def open_store(path=STORE_PATH):
    """Read-only: checks made in the app can never be written into the store."""
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=5)


def lookup(conn, step, name_orig, name_dest, amount):
    """ACCOUNT_COLUMNS for one transaction, using only rows with an earlier step."""
    r = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(cents), 0), MAX(step), COUNT(DISTINCT other), "
        "COALESCE(SUM(step >= ?), 0), COALESCE(SUM(CASE WHEN step >= ? THEN cents ELSE 0 END), 0), "
        "COALESCE(MAX(cents), 0), COALESCE(SUM(other = ?), 0) "
        "FROM received WHERE account = ? AND step < ?",
        (step - WINDOW, step - WINDOW, name_orig, name_dest, step),
    ).fetchone()
    s = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(cents), 0), MAX(step), COUNT(DISTINCT other) "
        "FROM sent WHERE account = ? AND step < ?",
        (name_orig, step),
    ).fetchone()
    values = [
        s[0], s[1], -1 if s[2] is None else step - s[2], s[3],
        r[0], r[1], -1 if r[2] is None else step - r[2], r[3], r[4], r[5], r[6],
        r[7],
    ]
    raw = {name: np.array([value], "int64") for name, value in zip(RAW, values)}
    return {name: float(v[0]) for name, v in derive(to_cents([amount]), raw).items()}


def main():
    # amount as float64 so cents are read exactly; the other columns match src/history.py
    df = pd.read_csv(
        CSV_PATH, usecols=["step", "type", "amount", "nameOrig", "nameDest", "isFraud"],
        dtype={"step": "int32", "type": "category", "amount": "float64", "nameOrig": "string",
               "nameDest": "string", "isFraud": "int8"},
    )
    print(f"full log: {len(df):,} rows", flush=True)
    build_store(df)
    print(f"store: {STORE_PATH.stat().st_size / 1e6:.0f} MB -> {STORE_PATH}", flush=True)
    df = add_account_features(df)
    df["amount"] = df["amount"].astype("float32")
    # The same rows as data/sample.pkl: same order, same seed.
    sample = df.groupby("isFraud").sample(frac=0.2, random_state=42).sort_values("step", kind="stable")
    sample.reset_index(drop=True).to_pickle(SAMPLE_V2_PATH)
    print(f"sample: {len(sample):,} rows, {int(sample['isFraud'].sum()):,} frauds -> {SAMPLE_V2_PATH}")


if __name__ == "__main__":
    main()
