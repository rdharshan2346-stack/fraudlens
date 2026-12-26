"""Serving side of the no-balance model: features from one transaction plus the
account history store, a risk score and SHAP reasons. Nothing here writes anything.

The model's own threshold is very close to 1, which would look odd on a 0-100 gauge,
so the score is shifted in log-odds to put that threshold at 70. The shift keeps the
order of all transactions. It is a risk score, not a probability.
"""
import math
import os
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost

from src.account_features import STORE_PATH, lookup, open_store
from src.scoring import MODELS_DIR

MODEL_C_PATH = MODELS_DIR / "model_c_v2.joblib"
SHOWN_THRESHOLD = 0.7


def store_path() -> Path:
    """FRAUD_ACCOUNT_DB overrides the default, mainly for tests."""
    return Path(os.environ.get("FRAUD_ACCOUNT_DB") or STORE_PATH)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


class NoBalanceScorer:
    def __init__(self, model_path: Path = MODEL_C_PATH):
        # Produced locally by src/model_c.py, so unpickling it here is safe.
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.feature_columns = bundle["feature_columns"]
        self.threshold = float(bundle["threshold"])
        self.model_name = f"{bundle['model_name']} (no balances)"

    def build_feature_row(self, txn: dict, conn) -> pd.DataFrame:
        """Balances in `txn` are ignored. History comes only from earlier steps of the store."""
        values = lookup(conn, txn["step"], txn["nameOrig"], txn["nameDest"], txn["amount"])
        values.update(
            amount=txn["amount"],
            hour_of_day=txn["step"] % 24,
            destIsMerchant=txn["nameDest"].startswith("M"),
        )
        for column in self.feature_columns:
            if column.startswith("type_"):
                values[column] = txn["type"] == column[5:]
        return pd.DataFrame([[values[c] for c in self.feature_columns]], columns=self.feature_columns,
                            dtype="float32")

    def score(self, txn: dict) -> dict:
        with closing(open_store(store_path())) as conn:
            row = self.build_feature_row(txn, conn)
        probability = float(self.model.predict_proba(row)[0, 1])
        margin = float(self.model.predict(row, output_margin=True)[0])
        high = probability >= self.threshold
        shifted = margin - _logit(self.threshold) + _logit(SHOWN_THRESHOLD)
        shown = 1 / (1 + math.exp(-shifted))
        # keep the number on screen on the same side of 70 as the label after rounding
        shown = max(shown, SHOWN_THRESHOLD) if high else min(shown, SHOWN_THRESHOLD - 0.01)
        contributions = self.model.get_booster().predict(xgboost.DMatrix(row), pred_contribs=True)[0][:-1]
        order = np.argsort(np.abs(contributions))[::-1][:3]
        values = row.iloc[0]
        return {
            "risk_score": shown,
            "risk_label": "high" if high else "low",
            "model_used": self.model_name,
            "top_features": [
                {"feature": self.feature_columns[i], "contribution": float(contributions[i]),
                 "value": float(values.iloc[i])}
                for i in order
            ],
            "sender_history": int(values.get("sender_past_count", 0)),
            "receiver_history": int(values.get("receiver_past_count", 0)),
        }
