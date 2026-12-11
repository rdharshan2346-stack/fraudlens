"""FastAPI fraud-scoring service.

Loads the model saved by src/train.py and exposes POST /predict, which
scores a single transaction and returns a fraud probability, a risk label,
and the top 3 features (by local SHAP contribution) driving that score.

Note on graph features: at inference time we only have one transaction, not
the historical sender/receiver network train.py builds the model on. We
fall back to the same "unseen account" defaults used for accounts the
training graph never saw (senderDegree=0, receiverDegree=0, repeatLinkCount=1).
SHAP showed these graph features carry negligible weight for this model
(see results/shap_bar.png), so the approximation has little effect on
the predicted probability.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier
from typing import Literal
from xgboost import XGBClassifier

from src.features import build_features

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

RISK_HIGH_THRESHOLD = 0.7
RISK_MEDIUM_THRESHOLD = 0.3

app = FastAPI(title="PaySim Fraud Detection API")

# best_model.joblib is produced locally by src/train.py in this same
# project, never from an untrusted/external source, so unpickling it here
# is safe.
_bundle = joblib.load(MODELS_DIR / "best_model.joblib")
_model = _bundle["model"]
_model_name = _bundle["model_name"]
_feature_columns = _bundle["feature_columns"]
_classifier = _model.named_steps["clf"] if hasattr(_model, "named_steps") else _model
_is_tree_model = isinstance(_classifier, (RandomForestClassifier, XGBClassifier))
_explainer = shap.TreeExplainer(_classifier) if _is_tree_model else None


class TransactionIn(BaseModel):
    step: int = Field(..., description="Simulation hour (1-744)")
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
    amount: float
    nameOrig: str
    oldbalanceOrg: float
    newbalanceOrig: float
    nameDest: str
    oldbalanceDest: float
    newbalanceDest: float


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionOut(BaseModel):
    fraud_probability: float
    risk_label: Literal["low", "medium", "high"]
    model_used: str
    top_features: list[FeatureContribution]


def risk_label_for(probability: float) -> Literal["low", "medium", "high"]:
    if probability >= RISK_HIGH_THRESHOLD:
        return "high"
    if probability >= RISK_MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def build_feature_row(txn: TransactionIn) -> pd.DataFrame:
    df = pd.DataFrame([txn.model_dump()])
    df["type"] = df["type"].astype("category")
    df = build_features(df)

    # No historical graph at inference time: use the same defaults train.py
    # applies to accounts unseen by the training graph.
    df["senderDegree"] = 0
    df["receiverDegree"] = 0
    df["repeatLinkCount"] = 1

    return df.reindex(columns=_feature_columns, fill_value=0)


def top_shap_contributions(X_row: pd.DataFrame, k: int = 3) -> list[FeatureContribution]:
    if _explainer is None:
        return []
    shap_values = _explainer.shap_values(X_row)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif np.asarray(shap_values).ndim == 3:
        shap_values = shap_values[:, :, 1]
    row_values = np.asarray(shap_values)[0]
    order = np.argsort(np.abs(row_values))[::-1][:k]
    return [
        FeatureContribution(feature=X_row.columns[i], contribution=float(row_values[i]))
        for i in order
    ]


@app.get("/health")
def health():
    return {"status": "ok", "model": _model_name}


@app.post("/predict", response_model=PredictionOut)
def predict(txn: TransactionIn):
    X_row = build_feature_row(txn)
    probability = float(_model.predict_proba(X_row)[0, 1])
    return PredictionOut(
        fraud_probability=probability,
        risk_label=risk_label_for(probability),
        model_used=_model_name,
        top_features=top_shap_contributions(X_row),
    )
