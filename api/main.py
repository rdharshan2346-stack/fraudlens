"""FastAPI fraud-scoring service.

Loads the model saved by src/train.py (via src.scoring.FraudScorer) and
exposes POST /predict, which scores a single transaction and returns a
fraud probability, a risk label, and the top 3 features (by local SHAP
contribution) driving that score. Beside it, `no_balances` holds the score of
the model that never sees balances (src/scoring_c.py). Every check is saved
(api/history.py); GET and DELETE /history read and clear them. POST /upload
scores a CSV file with the first model only (api/batch.py); uploaded rows are
not added to history.

With FRAUD_DEMO=1 (api/demo.py) nothing is saved, /history is closed, uploads are
smaller and requests are rate limited.
"""
import logging
import sqlite3

from fastapi import Depends, FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from api import batch, demo, history
from api.schemas import CheckOut, HistoryOut, TransactionIn, UploadOut
from src.scoring import FraudScorer
from src.scoring_c import NoBalanceScorer, store_path

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="PaySim Fraud Detection API")
scorer = FraudScorer()
if demo.enabled():
    # The saved random forest uses every core. A small shared server is faster and
    # leaner with one thread; the scores are the same.
    getattr(scorer.model, "named_steps", {}).get("clf", scorer.model).n_jobs = 1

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

app.add_middleware(demo.DemoGuard)  # does nothing unless FRAUD_DEMO=1
# Without this, a website could point its own domain at 127.0.0.1 ("DNS rebinding")
# and read the history from the visitor's browser. There is still no login: see README.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=demo.allowed_hosts())


def upload_limits() -> tuple[int, int]:
    """(rows, bytes) a CSV may have."""
    if demo.enabled():
        return demo.UPLOAD_MAX_ROWS, demo.UPLOAD_MAX_BYTES
    return batch.MAX_ROWS, batch.MAX_BYTES


def server_history():
    if demo.enabled():
        raise HTTPException(403, "The demo keeps no history on the server. Your checks stay in your browser.")


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # FastAPI's default reply echoes the input back, and NaN or Infinity cannot be
    # written as JSON, which would turn a 422 into a 500. So the input is left out.
    detail = [{"type": e["type"], "loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health():
    ready = scorer_c is not None and store_path().is_file()
    rows, size = upload_limits()
    return {"status": "ok", "model": scorer.model_name, "no_balances_ready": ready,
            "demo": demo.enabled(), "upload_max_rows": rows, "upload_max_bytes": size}


@app.post("/predict", response_model=CheckOut)
def predict(txn: TransactionIn):
    data = txn.model_dump()
    result = {**scorer.score(data), **score_without_balances(data)}
    if demo.enabled():
        return {**result, "saved": False, "demo": True}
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
    max_rows, max_bytes = upload_limits()
    data = file.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        size = f"{max_bytes // (1024 * 1024)} MB" if max_bytes >= 1024 * 1024 else f"{max_bytes // 1024} KB"
        raise HTTPException(413, f"The file is larger than {size}.")
    try:
        return batch.score_file(scorer, data, max_rows)
    except batch.FileError as error:
        raise HTTPException(422, str(error)) from None


@app.get("/history", response_model=HistoryOut, dependencies=[Depends(server_history)])
def get_history(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0, le=10**9)):
    return history.page(limit, offset)


@app.delete("/history", dependencies=[Depends(server_history)])
def delete_history():
    return {"deleted": history.clear()}
