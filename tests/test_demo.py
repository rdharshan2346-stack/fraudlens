"""Demo mode on and off. Off must behave exactly as a normal local install."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from api import demo

ROOT = Path(__file__).resolve().parent.parent
HEADER = "step,type,amount,nameOrig,oldbalanceOrg,newbalanceOrig,nameDest,oldbalanceDest,newbalanceDest"
ROW = "1,TRANSFER,181,C1,181,0,C2,0,0"


@pytest.fixture
def demo_mode(monkeypatch):
    monkeypatch.setenv("FRAUD_DEMO", "1")
    monkeypatch.setattr(demo, "limiter", demo.RateLimiter())


def csv_file(rows, row=ROW):
    return {"file": ("rows.csv", "\n".join([HEADER] + [row] * rows).encode(), "text/csv")}


# ---- off (the default) ----

def test_local_mode_is_the_default(client, txn):
    health = client.get("/health").json()
    assert (health["demo"], health["upload_max_rows"], health["upload_max_bytes"]) == (False, 10_000, 5 * 1024 * 1024)
    answers = [client.post("/predict", json=txn).json() for _ in range(35)]  # more than the demo allows
    assert all(a["saved"] and not a["demo"] for a in answers)
    assert client.get("/history").json()["total"] == 35
    assert client.post("/upload", files=csv_file(1001)).json()["scored"] == 1001
    assert client.delete("/history").json() == {"deleted": 35}


@pytest.mark.parametrize("value", ["", "0", "true", "yes"])
def test_only_1_switches_demo_mode_on(monkeypatch, value):
    monkeypatch.setenv("FRAUD_DEMO", value)
    assert not demo.enabled()


def test_local_mode_ignores_the_public_host_setting(monkeypatch):
    monkeypatch.setenv("FRAUD_ALLOWED_HOSTS", "evil.example")
    monkeypatch.setenv("RENDER_EXTERNAL_HOSTNAME", "name.onrender.com")
    assert demo.allowed_hosts() == ["127.0.0.1", "localhost"]


# ---- on ----

def test_the_host_gives_its_own_name(demo_mode, monkeypatch):
    monkeypatch.setenv("RENDER_EXTERNAL_HOSTNAME", "name.onrender.com")
    assert demo.allowed_hosts() == ["127.0.0.1", "localhost", "name.onrender.com"]


def test_only_the_first_few_visitors_are_logged(demo_mode, caplog):
    guard = demo.DemoGuard(app=None)
    request = {"type": "http", "method": "POST", "path": "/predict", "root_path": "",
               "headers": [(b"content-length", b"2"), (b"x-forwarded-for", b"203.0.113.5")],
               "client": ("10.0.0.9", 1)}
    with caplog.at_level("INFO", logger="uvicorn.error"):
        for _ in range(10):
            guard._refusal(request)
    lines = [m for m in caplog.messages if m.startswith("visitor check")]
    assert len(lines) == demo.VISITOR_CHECKS == 3
    assert "203.0.113.5" in lines[0] and "counted as 10.0.0.9" in lines[0]

def test_demo_saves_nothing(demo_mode, client, txn, temp_db):
    body = client.post("/predict", json=txn).json()
    assert body["demo"] is True and body["saved"] is False and body["risk_label"] == "high"
    assert not temp_db.exists()


def test_demo_closes_history_and_keeps_what_was_there(client, txn, monkeypatch):
    client.post("/predict", json=txn)  # saved in local mode
    monkeypatch.setenv("FRAUD_DEMO", "1")
    assert client.get("/history").status_code == 403
    assert client.delete("/history").status_code == 403
    monkeypatch.delenv("FRAUD_DEMO")
    assert client.get("/history").json()["total"] == 1


def test_demo_upload_limits(demo_mode, client):
    assert client.get("/health").json()["upload_max_rows"] == 1000
    assert client.post("/upload", files=csv_file(1000)).json()["scored"] == 1000
    too_many = client.post("/upload", files=csv_file(1001))
    assert too_many.status_code == 422 and "1,000 rows" in too_many.json()["detail"]
    too_big = client.post("/upload", files=csv_file(10, ROW + "," + "x" * 60_000))
    assert too_big.status_code == 413 and "512 KB" in too_big.json()["detail"]


def test_demo_refuses_a_large_or_unsized_request(demo_mode, client, txn):
    assert client.post("/predict", json={**txn, "note": "x" * 5000}).status_code == 413
    unsized = client.post("/predict", content=iter([b"{}"]), headers={"Content-Type": "application/json"})
    assert unsized.status_code == 411


def test_demo_limits_each_visitor(demo_mode, client, txn, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(demo, "limiter", demo.RateLimiter(clock=lambda: now[0]))
    assert [client.post("/predict", json=txn).status_code for _ in range(30)] == [200] * 30
    refused = client.post("/predict", json=txn)
    assert refused.status_code == 429 and refused.headers["Retry-After"] == "60"
    assert client.get("/health").status_code == 200  # reading is not limited
    now[0] += 61
    assert client.post("/predict", json=txn).status_code == 200


def test_demo_limits_uploads(demo_mode, client):
    assert [client.post("/upload", files=csv_file(1)).status_code for _ in range(4)] == [200, 200, 200, 429]


def test_limits_across_visitors_and_refusals_are_not_counted():
    now = [0.0]
    limiter = demo.RateLimiter(clock=lambda: now[0])
    assert [limiter.wait("/upload", "a") for _ in range(10)] == [0, 0, 0] + [60] * 7
    assert [limiter.wait("/upload", f"b{i}") for i in range(7)] == [0] * 7  # 10 in all
    assert limiter.wait("/upload", "c") == 60
    now[0] = 60.5
    assert limiter.wait("/upload", "a") == 0


def scope(forwarded=None, client=("10.0.0.9", 1234)):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return {"headers": headers, "client": client}


def test_visitor_address_cannot_be_faked_from_the_left(monkeypatch):
    assert demo.visitor(scope("1.1.1.1")) == "10.0.0.9"  # header ignored unless a proxy is declared
    monkeypatch.setenv("FRAUD_PROXY_HOPS", "1")
    assert demo.visitor(scope("6.6.6.6, 2.2.2.2")) == "2.2.2.2"
    assert demo.visitor(scope()) == "10.0.0.9"


@pytest.mark.parametrize("path", ["/predict%0A", "/upload%0A", "/predict/", "//predict", "/predict%00", "/history"])
def test_demo_has_no_way_around_the_limits(demo_mode, client, txn, path):
    big = client.post(path, json={**txn, "note": "x" * 100_000}, follow_redirects=False)
    small = client.post(path, json=txn, follow_redirects=False)
    assert (big.status_code, small.status_code) == (404, 404)


@pytest.mark.parametrize("addresses, visitors", [
    ([f"2001:db8:1:2::{i:x}" for i in range(1, 50)], 1),  # one customer's /64
    (["2001:db8:1:2::1", "2001:db8:1:3::1"], 2),
    (["::ffff:203.0.113.5", "203.0.113.5"], 1),
    (["203.0.113.5", "203.0.113.6"], 2),
    (["nonsense", "other nonsense"], 1),
])
def test_one_person_cannot_count_as_many(addresses, visitors):
    assert len({demo.visitor(scope(client=(a, 1))) for a in addresses}) == visitors


# ---- the public entry point, in its own process as it would be deployed ----

PUBLIC = """
from fastapi.testclient import TestClient
from api.site import app

from api.main import scorer
assert scorer.model.named_steps["clf"].n_jobs == 1  # one thread on a small server

client = TestClient(app, base_url="http://demo.example")
assert "<title>Fraud Desk</title>" in client.get("/").text
assert client.get("/api/health").json()["demo"] is True
txn = dict(step=1, type="TRANSFER", amount=181.0, nameOrig="C1", oldbalanceOrg=181.0, newbalanceOrig=0.0,
           nameDest="C2", oldbalanceDest=0.0, newbalanceDest=0.0)
codes = [client.post("/api/predict", json=txn).status_code for _ in range(31)]
assert codes == [200] * 30 + [429], codes
answer = TestClient(app, base_url="http://127.0.0.1", client=("198.51.100.7", 1)).post("/api/predict", json=txn)
assert answer.json()["fraud_probability"] == EXPECTED, answer.json()  # the same score as with every core
assert client.get("/api/history").status_code == 403
assert client.delete("/api/history").status_code == 403
for path in ("/", "/api/health"):
    assert TestClient(app, base_url="http://other.example").get(path).status_code == 400, path
for path in ("/api//predict%0A", "/api//upload%0A", "/api/predict%0A"):
    assert client.post(path, json=txn).status_code == 404, path
for path in ("/history", "/predict", "/api/openapi.json/../../README.md", "/../README.md"):
    assert client.get(path).status_code == 404, path
print("public ok")
"""


def run_public(code, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("FRAUD_")}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**clean, **env},
                          capture_output=True, text=True, timeout=300)


def test_public_entry_point_refuses_to_start_without_demo_mode():
    result = run_public("import api.site")
    assert result.returncode != 0 and "FRAUD_DEMO=1" in result.stderr


def test_public_entry_point(tmp_path, client, txn):
    if not (ROOT / "frontend" / "dist" / "index.html").is_file():
        pytest.skip("the web app is not built (cd frontend && npm run build)")
    history = tmp_path / "public.db"
    local = client.post("/predict", json={**txn, "nameOrig": "C1", "nameDest": "C2"}).json()["fraud_probability"]
    result = run_public(PUBLIC.replace("EXPECTED", repr(local)), FRAUD_DEMO="1", FRAUD_ALLOWED_HOSTS="demo.example", FRAUD_HISTORY_DB=str(history))
    assert result.returncode == 0, result.stderr[-3000:]
    assert not history.exists()
