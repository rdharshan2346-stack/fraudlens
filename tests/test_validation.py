import json

import pytest

from api.schemas import MAX_MONEY

MONEY = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def assert_rejected(response, field):
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert any(field in problem["loc"] for problem in detail), detail
    assert all(problem["msg"] for problem in detail)


@pytest.mark.parametrize("field", MONEY)
@pytest.mark.parametrize("value", [-1, -0.01, 1e39, MAX_MONEY * 10, "abc", "1e400", None])
def test_bad_money_is_rejected(client, txn, field, value):
    assert_rejected(client.post("/predict", json={**txn, field: value}), field)


# These are not valid JSON, but Python's parser accepts them, so they reach validation.
@pytest.mark.parametrize("field", MONEY)
@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_non_finite_numbers_give_422_not_500(client, txn, field, literal):
    body = json.dumps({**txn, field: "HERE"}).replace('"HERE"', literal)
    assert_rejected(client.post("/predict", content=body, headers={"Content-Type": "application/json"}), field)


@pytest.mark.parametrize("field, value", [
    ("step", 0), ("step", 745), ("step", -3), ("step", 1.5), ("step", 1e39),
    ("type", "REFUND"), ("type", "transfer"), ("type", ""),
    ("nameOrig", ""), ("nameOrig", "   "), ("nameDest", ""), ("nameDest", "C" * 65),
])
def test_bad_step_type_or_account_is_rejected(client, txn, field, value):
    assert_rejected(client.post("/predict", json={**txn, field: value}), field)


def test_missing_field_and_broken_json_are_422(client, txn):
    del txn["amount"]
    assert_rejected(client.post("/predict", json=txn), "amount")
    response = client.post("/predict", content="{nope", headers={"Content-Type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize("changes", [
    {"step": 1}, {"step": 744}, {"amount": 0}, {"amount": MAX_MONEY},
    {"amount": 5000.0},  # more than the 181 balance: PaySim has such rows
    {"amount": 92_445_516.64, "oldbalanceDest": 356_015_889.35},  # PaySim's largest values
])
def test_unusual_but_legitimate_values_are_scored(client, txn, changes):
    response = client.post("/predict", json={**txn, **changes})
    assert response.status_code == 200, response.text
    assert 0 <= response.json()["fraud_probability"] <= 1


def test_rejected_requests_are_not_saved(client, txn):
    client.post("/predict", json={**txn, "amount": -1})
    assert client.get("/history").json()["total"] == 0


def test_unknown_host_header_is_refused(client):
    assert client.get("/history", headers={"Host": "attacker.example"}).status_code == 400
    assert client.delete("/history", headers={"Host": "attacker.example"}).status_code == 400
