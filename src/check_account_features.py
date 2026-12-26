"""Check both the vectorised features and the store lookup against brute force."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.account_features import ACCOUNT_COLUMNS, WINDOW, add_account_features, build_store, lookup, open_store


def synthetic_log(seed, n=500):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "step": rng.integers(1, 80, n).astype("int32"),
        "nameOrig": rng.choice([f"C{i}" for i in range(15)], n),
        "nameDest": rng.choice([f"D{i}" for i in range(8)], n),
        "amount": rng.integers(1, 10_000_000, n) / 100,
    })


def brute_force(df, row):
    past = df[df["step"] < row["step"]]
    sent = past[past["nameOrig"] == row["nameOrig"]]
    got = past[past["nameDest"] == row["nameDest"]]
    day = got[got["step"] >= row["step"] - WINDOW]
    cents = lambda frame: int(np.round(frame["amount"] * 100).sum())
    amount = round(row["amount"] * 100)
    values = {
        "sender_past_count": len(sent),
        "sender_past_amount": cents(sent) / 100,
        "sender_hours_since_last": row["step"] - sent["step"].max() if len(sent) else -1,
        "sender_past_receivers": sent["nameDest"].nunique(),
        "receiver_past_count": len(got),
        "receiver_past_amount": cents(got) / 100,
        "receiver_hours_since_last": row["step"] - got["step"].max() if len(got) else -1,
        "receiver_past_senders": got["nameOrig"].nunique(),
        "pair_past_count": int((got["nameOrig"] == row["nameOrig"]).sum()),
        "receiver_count_24h": len(day),
        "receiver_amount_24h": cents(day) / 100,
        "amount_vs_receiver_mean": amount / (cents(got) / len(got)) if len(got) else -1,
        "amount_vs_receiver_max": amount / round(got["amount"].max() * 100) if len(got) else -1,
    }
    return np.array([values[c] for c in ACCOUNT_COLUMNS], "float32")


def check(seed, folder):
    df = synthetic_log(seed)
    fast = add_account_features(df.copy())[ACCOUNT_COLUMNS].to_numpy("float32")
    build_store(df, Path(folder) / f"{seed}.db")
    conn = open_store(Path(folder) / f"{seed}.db")
    try:
        for i, row in df.iterrows():
            truth = brute_force(df, row)
            np.testing.assert_array_equal(fast[i], truth)
            stored = lookup(conn, int(row["step"]), row["nameOrig"], row["nameDest"], row["amount"])
            np.testing.assert_array_equal(np.array([stored[c] for c in ACCOUNT_COLUMNS], "float32"), truth)
    finally:
        conn.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        for seed in range(4):
            check(seed, folder)
    print("vectorised features and store lookup both match brute force exactly on 4 random logs")
