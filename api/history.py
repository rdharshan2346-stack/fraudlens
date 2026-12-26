"""Every single check, kept in SQLite.

The database is data/history.db (git-ignored). Set FRAUD_HISTORY_DB to use
another file, which the tests do so they never touch the real one. The path is
read on each call and nothing is created until the first use.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "history.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT NOT NULL,   -- UTC, ISO 8601
    txn               TEXT NOT NULL,   -- JSON
    fraud_probability REAL NOT NULL,
    risk_label        TEXT NOT NULL,
    model_used        TEXT NOT NULL,
    top_features      TEXT NOT NULL    -- JSON
)
"""


@contextmanager
def _connect():
    """One short-lived connection per operation: FastAPI runs requests on several threads."""
    path = Path(os.environ.get("FRAUD_HISTORY_DB") or DEFAULT_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5)
    try:
        conn.row_factory = sqlite3.Row
        with conn:  # commits, or rolls back on an error
            conn.execute(SCHEMA)
            yield conn
    finally:
        conn.close()


def save(txn: dict, result: dict) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO checks (created_at, txn, fraud_probability, risk_label, model_used, top_features) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                json.dumps(txn),
                result["fraud_probability"],
                result["risk_label"],
                result["model_used"],
                json.dumps(result["top_features"]),
            ),
        )


def page(limit: int, offset: int) -> dict:
    """Newest first."""
    with _connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM checks").fetchone()[0]
        rows = conn.execute("SELECT * FROM checks ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    items = [
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "transaction": json.loads(r["txn"]),
            "fraud_probability": r["fraud_probability"],
            "risk_label": r["risk_label"],
            "model_used": r["model_used"],
            "top_features": json.loads(r["top_features"]),
        }
        for r in rows
    ]
    return {"total": total, "items": items}


def clear() -> int:
    with _connect() as conn:
        return conn.execute("DELETE FROM checks").rowcount
