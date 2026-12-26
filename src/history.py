"""History/graph features computed on the FULL log, using only earlier time steps.

For every transaction, "past" means rows with a strictly smaller `step`. Rows in
the same hour never see each other, because their order inside the hour is unknown.
Only account ids, step and amount are used: no balances, no labels.

Run `python -m src.history` to build the 20% modelling sample in data/sample.pkl.
The features are computed on all 6.36M rows first, then sampled.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import CSV_PATH, DTYPES

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample.pkl"

HISTORY_COLUMNS = [
    "sender_past_count", "sender_past_amount", "sender_hours_since_last", "sender_past_receivers",
    "receiver_past_count", "receiver_past_amount", "receiver_hours_since_last", "receiver_past_senders",
    "pair_past_count",
]


def past_stats(key, step, amount):
    """Per row: count and total amount of same-key rows at earlier steps, and hours
    since the most recent one (-1 if there is none). Fully vectorised."""
    n = len(key)
    order = np.lexsort((step, key))  # by key, then time
    k, s = key[order], step[order]
    idx = np.arange(n)
    new_key = np.r_[True, k[1:] != k[:-1]]
    new_block = new_key | np.r_[True, s[1:] != s[:-1]]  # block = one (key, step)
    key_start = np.maximum.accumulate(np.where(new_key, idx, 0))
    block_start = np.maximum.accumulate(np.where(new_block, idx, 0))

    cumulative = np.r_[0.0, np.cumsum(amount[order], dtype="float64")]
    has_past = block_start > key_start
    count = block_start - key_start
    total = cumulative[block_start] - cumulative[key_start]
    since = np.where(has_past, s - s[np.maximum(block_start - 1, 0)], -1)

    out = [np.empty(n, "int32"), np.empty(n, "float32"), np.empty(n, "int32")]
    for target, values in zip(out, (count, total, since)):
        target[order] = values
    return out


def add_history_features(df):
    """Attach HISTORY_COLUMNS. `df` must be the complete log, not a sample."""
    sender = pd.factorize(df["nameOrig"])[0].astype("int64")
    receiver = pd.factorize(df["nameDest"])[0].astype("int64")
    pair = pd.factorize(sender * (receiver.max() + 1) + receiver)[0]
    step = df["step"].to_numpy()
    amount = df["amount"].to_numpy()

    for name, key in (("sender", sender), ("receiver", receiver)):
        count, total, since = past_stats(key, step, amount)
        df[f"{name}_past_count"] = count
        df[f"{name}_past_amount"] = total
        df[f"{name}_hours_since_last"] = since
    df["pair_past_count"] = past_stats(pair, step, amount)[0]

    # Graph degree = distinct counterparties seen earlier. Count only the first
    # time each (sender, receiver) link appears.
    first_link = np.zeros(len(df), "float32")
    order = np.lexsort((step, pair))
    first_link[order[np.r_[True, pair[order][1:] != pair[order][:-1]]]] = 1
    df["sender_past_receivers"] = past_stats(sender, step, first_link)[1].astype("int32")
    df["receiver_past_senders"] = past_stats(receiver, step, first_link)[1].astype("int32")
    return df


def main():
    df = pd.read_csv(CSV_PATH, dtype=DTYPES)
    print(f"full log: {len(df):,} rows, {int(df['isFraud'].sum()):,} frauds")
    df = add_history_features(df)
    for name in ("nameOrig", "nameDest"):
        print(f"{name}: {df[name].nunique():,} distinct accounts")
    print(f"rows with sender history: {(df['sender_past_count'] > 0).mean():.3%}, "
          f"receiver history: {(df['receiver_past_count'] > 0).mean():.3%}")
    sample = df.groupby("isFraud").sample(frac=0.2, random_state=42).sort_values("step", kind="stable")
    sample = sample.reset_index(drop=True)
    SAMPLE_PATH.parent.mkdir(exist_ok=True)
    sample.to_pickle(SAMPLE_PATH)
    print(f"sample: {len(sample):,} rows, {int(sample['isFraud'].sum()):,} frauds -> {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
