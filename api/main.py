"""FastAPI fraud-scoring service.

Loads the model saved by src/train.py (via src.scoring.FraudScorer) and
exposes POST /predict, which scores a single transaction and returns a
fraud probability, a risk label, and the top 3 features (by local SHAP
contribution) driving that score. Beside it, `no_balances` holds the score of
the model that never sees balances (src/scoring_c.py). Every check is saved
(api/history.py); GET and DELETE /history read and clear them. POST /upload
scores a CSV file with the first model only (api/batch.py); uploaded rows are
not added to history.
"""
import logging
import sqlite3

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from api import batch, history
from api.schemas import CheckOut, HistoryOut, TransactionIn, UploadOut
from src.scoring import FraudScorer
from src.scoring_c import NoBalanceScorer, store_path

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="PaySim Fraud Detection API")
scorer = FraudScorer()

NOT_BUILT = "The no-balance model is not set up. See \"No-balance model\" in the README."
try:
    scorer_c = NoBalanceScorer()
except OSError:  # no model file: the app still works with the first model
    scorer_c = None


def score_without_balances(data: dict) -> dict:
    if scorer_c is None:
        return {"no_balances": None, "no_balances_error": NOT_BUILT}
    try:
        return {"no_balances": scorer_c.score(data), "no_balances_error": None}
    except (sqlite3.Error, OSError):
        log.exception("Could not score without balances")
        return {"no_balances": None, "no_balances_error": NOT_BUILT}

# Without this, a website could point its own domain at 127.0.0.1 ("DNS rebinding")
# and read the history from the visitor's browser. There is still no login: see README.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # FastAPI's default reply echoes the input back, and NaN or Infinity cannot be
    # written as JSON, which would turn a 422 into a 500. So the input is left out.
    detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health():
    ready = scorer_c is not None and store_path().is_file()
    return {"status": "ok", "model": scorer.model_name, "no_balances_ready": ready}


@app.post("/predict", response_model=CheckOut)
def predict(txn: TransactionIn):
    data = txn.model_dump()
    result = {**scorer.score(data), **score_without_balances(data)}
    try:
        history.save(data, result)
        saved = True
    except (sqlite3.Error, OSError):
        # The score is still useful; "saved": false says the record is missing.
        log.exception("Could not save the check to history")
        saved = False
    return {**result, "saved": saved}


@app.post("/upload", response_model=UploadOut)
def upload(file: UploadFile):
    data = file.file.read(batch.MAX_BYTES + 1)
    if len(data) > batch.MAX_BYTES:
        raise HTTPException(413, f"The file is larger than {batch.MAX_BYTES // (1024 * 1024)} MB.")
    try:
        return batch.score_file(scorer, data)
    except batch.FileError as error:
        raise HTTPException(422, str(error)) from None


@app.get("/history", response_model=HistoryOut)
def get_history(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0, le=10**9)):
    return history.page(limit, offset)


@app.delete("/history")
def delete_history():
    return {"deleted": history.clear()}
