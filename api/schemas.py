"""Request/response shapes and input limits for the API."""
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

# PaySim's largest value is about 3.6e8. Anything above this is a mistake, and far
# larger numbers (1e39) overflow the float32 values the model works with.
MAX_MONEY = 1e12

Money = Annotated[float, Field(ge=0, le=MAX_MONEY, allow_inf_nan=False)]
AccountId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
RiskLabel = Literal["low", "medium", "high"]


class TransactionIn(BaseModel):
    """One transaction. There is deliberately no amount-versus-balance check:
    PaySim has legitimate payments larger than the recorded balance."""

    step: int = Field(..., ge=1, le=744, description="Simulation hour (1-744)")
    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
    amount: Money
    nameOrig: AccountId
    oldbalanceOrg: Money
    newbalanceOrig: Money
    nameDest: AccountId
    oldbalanceDest: Money
    newbalanceDest: Money


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionOut(BaseModel):
    fraud_probability: float
    risk_label: RiskLabel
    model_used: str
    top_features: list[FeatureContribution]


class CheckOut(PredictionOut):
    saved: bool = Field(..., description="False if the check could not be written to history")


class ScoredRow(BaseModel):
    line: int
    transaction: TransactionIn
    fraud_probability: float
    risk_label: RiskLabel


class RowError(BaseModel):
    line: int
    message: str


class UploadOut(BaseModel):
    total_rows: int
    scored: int
    rejected: int
    counts: dict[RiskLabel, int]
    riskiest: list[ScoredRow]
    errors: list[RowError]
    results_csv: str


class HistoryItem(PredictionOut):
    id: int
    created_at: str
    transaction: TransactionIn


class HistoryOut(BaseModel):
    total: int
    items: list[HistoryItem]
