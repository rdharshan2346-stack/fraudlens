"""FastAPI fraud-scoring service.

Loads the model saved by src/train.py (via src.scoring.FraudScorer) and
exposes POST /predict, which scores a single transaction and returns a
fraud probability, a risk label, and the top 3 features (by local SHAP
contribution) driving that score.
"""
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.scoring import FraudScorer

app = FastAPI(title="PaySim Fraud Detection API")
scorer = FraudScorer()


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


@app.get("/health")
def health():
    return {"status": "ok", "model": scorer.model_name}


@app.post("/predict", response_model=PredictionOut)
def predict(txn: TransactionIn):
    return scorer.score(txn.model_dump())
