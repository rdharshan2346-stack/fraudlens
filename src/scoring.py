"""Shared fraud-scoring logic used by both the FastAPI service (api/main.py)
and the Streamlit dashboard (app.py), so the two surfaces never drift.

Note on graph features: at inference time we only have one transaction, not
the historical sender/receiver network train.py builds the model on. We
fall back to the same "unseen account" defaults used for accounts the
training graph never saw (senderDegree=0, receiverDegree=0, repeatLinkCount=1).
SHAP (phase 4) showed these graph features carry negligible weight for this
model, so the approximation has little effect on the predicted probability.
"""
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.features import build_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

RISK_HIGH_THRESHOLD = 0.7
RISK_MEDIUM_THRESHOLD = 0.3

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


class FraudScorer:
    def __init__(self, model_path: Path = MODELS_DIR / "best_model.joblib"):
        # best_model.joblib is produced locally by src/train.py in this same
        # project, never from an untrusted/external source, so unpickling it
        # here is safe.
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.model_name = bundle["model_name"]
        self.feature_columns = bundle["feature_columns"]

        classifier = self.model.named_steps["clf"] if hasattr(self.model, "named_steps") else self.model
        self.explainer = (
            shap.TreeExplainer(classifier)
            if isinstance(classifier, (RandomForestClassifier, XGBClassifier))
            else None
        )

    def build_feature_row(self, txn: dict) -> pd.DataFrame:
        df = pd.DataFrame([txn])
        df["type"] = df["type"].astype("category")
        df = build_features(df)

        df["senderDegree"] = 0
        df["receiverDegree"] = 0
        df["repeatLinkCount"] = 1

        return df.reindex(columns=self.feature_columns, fill_value=0)

    def top_shap_contributions(self, X_row: pd.DataFrame, k: int = 3) -> list[dict]:
        if self.explainer is None:
            return []
        shap_values = self.explainer.shap_values(X_row)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif np.asarray(shap_values).ndim == 3:
            shap_values = shap_values[:, :, 1]
        row_values = np.asarray(shap_values)[0]
        order = np.argsort(np.abs(row_values))[::-1][:k]
        return [
            {"feature": X_row.columns[i], "contribution": float(row_values[i])}
            for i in order
        ]

    @staticmethod
    def risk_label_for(probability: float) -> Literal["low", "medium", "high"]:
        if probability >= RISK_HIGH_THRESHOLD:
            return "high"
        if probability >= RISK_MEDIUM_THRESHOLD:
            return "medium"
        return "low"

    def score(self, txn: dict) -> dict:
        X_row = self.build_feature_row(txn)
        probability = float(self.model.predict_proba(X_row)[0, 1])
        return {
            "fraud_probability": probability,
            "risk_label": self.risk_label_for(probability),
            "model_used": self.model_name,
            "top_features": self.top_shap_contributions(X_row),
        }
