"""Do no-balance scores change with the smaller store? Measured on real rows and on
new payments that are not in the log.

    python -m src.compare_stores      # writes results/store_comparison.csv

Accounts "from the log" are taken from random log rows, so busy accounts come up as
often as they would in real traffic. A new payment happens in a later hour than the
row the account was taken from, with a type and amount borrowed from another row.
"""
from contextlib import closing

import numpy as np
import pandas as pd

from src.account_features import SAMPLE_V2_PATH, STORE_PATH, open_store
from src.scoring_c import NoBalanceScorer
from src.slim_store import SMALL_STORE_PATH
from src.train import RESULTS_DIR

N = 5_000
PERSON_TYPES = ["TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]


def new_payments(log, rng):
    """{scenario: list of transactions}."""
    person = log[log["nameDest"].str.startswith("C")]
    merchant = log[log["nameDest"].str.startswith("M")]

    def draw(frame):
        return frame.iloc[rng.integers(len(frame), size=N)]

    def build(sender, receiver, shape, after):
        later = np.minimum(after + 1 + (rng.random(N) * (744 - after)).astype(int), 744)
        return [
            {"step": int(step), "type": t, "amount": float(a), "nameOrig": o, "nameDest": d}
            for step, t, a, o, d in zip(later, shape["type"], shape["amount"].round(2), sender, receiver)
        ]

    brand_new_sender = [f"C-new-sender-{i}" for i in range(N)]
    brand_new_receiver = [f"C-new-receiver-{i}" for i in range(N)]
    cases = {}
    cases["both accounts new"] = build(brand_new_sender, brand_new_receiver, draw(person), np.zeros(N, int))
    got = draw(person)
    cases["new sender, person from the log"] = build(
        brand_new_sender, got["nameDest"], draw(person), got["step"].to_numpy())
    # every account equally likely, so rarely paid ones come up far more often
    even = draw(person.drop_duplicates("nameDest"))
    cases["new sender, person picked evenly by account"] = build(
        brand_new_sender, even["nameDest"], draw(person), even["step"].to_numpy())
    shop = draw(merchant)
    cases["new sender, merchant from the log"] = build(
        brand_new_sender, shop["nameDest"], draw(merchant), shop["step"].to_numpy())
    paid = draw(person)
    cases["sender from the log, new receiver"] = build(
        paid["nameOrig"], brand_new_receiver, draw(person), paid["step"].to_numpy())
    paid, got = draw(person), draw(person)
    cases["sender and person both from the log"] = build(
        paid["nameOrig"], got["nameDest"], draw(person),
        np.maximum(paid["step"].to_numpy(), got["step"].to_numpy()))
    return cases


def scores(scorer, store, transactions):
    """(model inputs, scores) for every transaction, using one store."""
    with closing(open_store(store)) as conn:
        rows = pd.concat([scorer.build_feature_row(t, conn) for t in transactions], ignore_index=True)
    return rows, scorer.model.predict_proba(rows)[:, 1]


def compare(name, scorer, transactions):
    full_inputs, full = scores(scorer, STORE_PATH, transactions)
    small_inputs, small = scores(scorer, SMALL_STORE_PATH, transactions)
    points = np.abs(small - full) * 100  # points on the 0-100 gauge
    differ = points > 1e-6
    flagged_full, flagged_small = full >= scorer.threshold, small >= scorer.threshold
    return {
        "payments": name, "n": len(full),
        "inputs_differ": (full_inputs != small_inputs).any(axis=1).mean(),
        "scores_differ": differ.mean(),
        "differ_by_1_point_or_more": (points >= 1).mean(),
        "differ_by_10_points_or_more": (points >= 10).mean(),
        "median_points_when_different": float(np.median(points[differ])) if differ.any() else 0.0,
        "largest_points": points.max(),
        "label_changes": (flagged_full != flagged_small).mean(),
        "flagged_full": int(flagged_full.sum()),
        "flagged_small": int(flagged_small.sum()),
        "flag_lost": int((flagged_full & ~flagged_small).sum()),
        "flag_gained": int((~flagged_full & flagged_small).sum()),
    }


def main():
    rng = np.random.default_rng(42)
    log = pd.read_pickle(SAMPLE_V2_PATH)[["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]]
    log = log.assign(amount=log["amount"].astype("float64"), type=log["type"].astype(str),
                     nameOrig=log["nameOrig"].astype(str), nameDest=log["nameDest"].astype(str))
    real = pd.concat([log[log["isFraud"] == 1], log[log["isFraud"] == 0].sample(N, random_state=42)])
    scorer = NoBalanceScorer()
    rows = [compare("real PaySim rows", scorer, real.drop(columns="isFraud").to_dict("records"))]
    print(pd.Series(rows[0]).to_string(), flush=True)
    for name, transactions in new_payments(log, rng).items():
        rows.append(compare(name, scorer, transactions))
        print(pd.Series(rows[-1]).to_string(), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "store_comparison.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
