"""FastAPI fraud-scoring service.

Loads the model saved by src/train.py (via src.scoring.FraudScorer) and
exposes POST /predict, which scores a single transaction and returns a
fraud probability, a risk label, and the top 3 features (by local SHAP
contribution) driving that score.
"""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import PredictionOut, TransactionIn
from src.scoring import FraudScorer

app = FastAPI(title="PaySim Fraud Detection API")
scorer = FraudScorer()


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # FastAPI's default reply echoes the input back, and NaN or Infinity cannot be
    # written as JSON, which would turn a 422 into a 500. So the input is left out.
    detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health():
    return {"status": "ok", "model": scorer.model_name}


@app.post("/predict", response_model=PredictionOut)
def predict(txn: TransactionIn):
    return scorer.score(txn.model_dump())
