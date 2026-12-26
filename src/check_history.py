"""Check the vectorised history features against a slow, obviously-correct version."""
import numpy as np
import pandas as pd

from src.history import HISTORY_COLUMNS, add_history_features


def brute_force(df):
    rows = []
    for _, r in df.iterrows():
        past = df[df["step"] < r["step"]]
        out = {}
        for name, col, other in (("sender", "nameOrig", "nameDest"), ("receiver", "nameDest", "nameOrig")):
            h = past[past[col] == r[col]]
            out[f"{name}_past_count"] = len(h)
            out[f"{name}_past_amount"] = h["amount"].sum()
            out[f"{name}_hours_since_last"] = r["step"] - h["step"].max() if len(h) else -1
            out["sender_past_receivers" if name == "sender" else "receiver_past_senders"] = h[other].nunique()
        out["pair_past_count"] = int(((past["nameOrig"] == r["nameOrig"]) & (past["nameDest"] == r["nameDest"])).sum())
        rows.append(out)
    return pd.DataFrame(rows)


rng = np.random.default_rng(0)
for trial in range(5):
    n = 400
    df = pd.DataFrame({
        "step": rng.integers(1, 30, n).astype("int32"),
        "nameOrig": rng.choice([f"C{i}" for i in range(15)], n),
        "nameDest": rng.choice([f"D{i}" for i in range(10)], n),
        "amount": rng.integers(1, 1000, n).astype("float32"),
    })
    fast = add_history_features(df.copy())
    np.testing.assert_allclose(fast[HISTORY_COLUMNS].to_numpy(float),
                               brute_force(df)[HISTORY_COLUMNS].to_numpy(float))
print("history features match brute force on 5 random logs")
