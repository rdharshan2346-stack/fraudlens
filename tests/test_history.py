from datetime import datetime

import pytest


def test_starts_empty(client):
    assert client.get("/history").json() == {"total": 0, "items": []}


def test_a_check_is_saved_with_input_score_label_reasons_and_time(client, txn, temp_db):
    result = client.post("/predict", json=txn).json()
    assert result["saved"] is True
    assert temp_db.exists()

    [item] = client.get("/history").json()["items"]
    assert item["transaction"] == txn
    assert item["fraud_probability"] == result["fraud_probability"]
    assert item["risk_label"] == result["risk_label"]
    assert item["model_used"] == result["model_used"]
    assert item["top_features"] == result["top_features"]
    assert len(item["top_features"]) == 3
    assert datetime.fromisoformat(item["created_at"]).utcoffset().total_seconds() == 0


def test_newest_first_and_paged(client, txn):
    for amount in (10, 20, 30):
        client.post("/predict", json={**txn, "amount": amount})
    first = client.get("/history", params={"limit": 2}).json()
    rest = client.get("/history", params={"limit": 2, "offset": 2}).json()
    assert first["total"] == rest["total"] == 3
    assert [i["transaction"]["amount"] for i in first["items"]] == [30, 20]
    assert [i["transaction"]["amount"] for i in rest["items"]] == [10]


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 501}, {"offset": -1}, {"offset": 10**30}])
def test_bad_page_parameters(client, params):
    assert client.get("/history", params=params).status_code == 422


def test_delete_removes_everything(client, txn):
    client.post("/predict", json=txn)
    client.post("/predict", json=txn)
    assert client.delete("/history").json() == {"deleted": 2}
    assert client.get("/history").json()["total"] == 0
    assert client.delete("/history").json() == {"deleted": 0}


def test_score_is_still_returned_if_saving_fails(client, txn, tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_HISTORY_DB", str(tmp_path))  # a folder cannot be opened as a database
    response = client.post("/predict", json=txn)
    assert response.status_code == 200
    assert response.json()["saved"] is False
