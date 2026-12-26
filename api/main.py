"""FastAPI fraud-scoring service.

Loads the model saved by src/train.py (via src.scoring.FraudScorer) and
exposes POST /predict, which scores a single transaction and returns a
fraud probability, a risk label, and the top 3 features (by local SHAP
contribution) driving that score. Every check is saved (api/history.py);
GET and DELETE /history read and clear them.
"""
import logging
import sqlite3

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api import history
from api.schemas import CheckOut, HistoryOut, TransactionIn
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


@app.post("/predict", response_model=CheckOut)
def predict(txn: TransactionIn):
    data = txn.model_dump()
    result = scorer.score(data)
    try:
        history.save(data, result)
        saved = True
    except (sqlite3.Error, OSError):
        # The score is still useful; "saved": false says the record is missing.
        logging.getLogger("uvicorn.error").exception("Could not save the check to history")
        saved = False
    return {**result, "saved": saved}


@app.get("/history", response_model=HistoryOut)
def get_history(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0, le=10**9)):
    return history.page(limit, offset)


@app.delete("/history")
def delete_history():
    return {"deleted": history.clear()}
