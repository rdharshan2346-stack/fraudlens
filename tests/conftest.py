"""Shared fixtures. The API loads models/best_model.joblib, so it must exist.

No test may touch data/history.db: every test gets a temporary database, and the
session fails if the real one changed while the tests ran (also the case if you
use the app at the same time). The account history store is only ever read, and
the session checks that too.
"""
import pytest
from fastapi.testclient import TestClient

from api import history
from api.main import app
from src.account_features import STORE_PATH


def _snapshot(path):
    return (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None


@pytest.fixture(scope="session", autouse=True)
def real_database_is_untouched():
    before = _snapshot(history.DEFAULT_DB), _snapshot(STORE_PATH)
    yield
    assert _snapshot(history.DEFAULT_DB) == before[0], "data/history.db changed during the tests"
    assert _snapshot(STORE_PATH) == before[1], "data/account_history.db changed during the tests"


@pytest.fixture(autouse=True)
def local_mode(monkeypatch):
    """Tests run as a normal local install unless they switch demo mode on."""
    for name in ("FRAUD_DEMO", "FRAUD_PROXY_HOPS", "FRAUD_ALLOWED_HOSTS", "RENDER"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    path = tmp_path / "history.db"
    monkeypatch.setenv("FRAUD_HISTORY_DB", str(path))
    return path


@pytest.fixture
def client():
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def txn():
    """The sample fraud from app.py."""
    return dict(
        step=1, type="TRANSFER", amount=181.0,
        nameOrig="C1231006815", oldbalanceOrg=181.0, newbalanceOrig=0.0,
        nameDest="C1666544295", oldbalanceDest=0.0, newbalanceDest=0.0,
    )
