import csv
import io
import random

import numpy as np
import pytest

from api.batch import COLUMNS, MAX_BYTES, MAX_ROWS, feature_matrix
from api.main import scorer


def to_csv(rows, columns=COLUMNS):
    out = io.StringIO()
    writer = csv.DictWriter(out, columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def upload(client, content):
    data = content.encode() if isinstance(content, str) else content
    return client.post("/upload", files={"file": ("test.csv", data, "text/csv")})


def varied_rows(n=60):
    rng = random.Random(0)
    rows = []
    for i in range(n):
        old = round(rng.uniform(0, 500_000), 2)
        amount = old if i % 3 == 0 else round(rng.uniform(0, 600_000), 2)
        rows.append(dict(
            step=rng.randint(1, 744),
            type=["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"][i % 5],
            amount=amount,
            nameOrig=f"C{i}",
            oldbalanceOrg=old,
            newbalanceOrig=round(max(old - amount, 0), 2),
            nameDest=f"{'M' if i % 7 == 0 else 'C'}{1000 + i}",
            oldbalanceDest=round(rng.uniform(0, 100_000), 2),
            newbalanceDest=round(rng.uniform(0, 700_000), 2),
        ))
    return rows


def test_upload_scores_equal_predict_scores(client, txn):
    rows = [txn, *varied_rows()]
    body = upload(client, to_csv(rows)).json()
    scored = list(csv.DictReader(io.StringIO(body["results_csv"])))
    assert len(scored) == len(rows)

    for row, result in zip(rows, scored):
        single = client.post("/predict", json=row).json()
        assert float(result["fraud_probability"]) == pytest.approx(single["fraud_probability"], abs=1e-12)
        assert result["risk_label"] == single["risk_label"]
    assert {r["risk_label"] for r in scored} >= {"high", "low"}  # the comparison covers both


def test_batch_features_equal_single_row_features(txn):
    # Catches drift in features the model barely uses, which the scores would hide.
    rows = [txn, *varied_rows()]
    batch = feature_matrix(scorer, rows)
    single = np.vstack([scorer.build_feature_row(row).to_numpy(float) for row in rows])
    assert list(batch.columns) == scorer.feature_columns
    np.testing.assert_array_equal(batch.to_numpy(float), single)


def test_counts_and_riskiest(client, txn):
    body = upload(client, to_csv([txn, *varied_rows()])).json()
    assert sum(body["counts"].values()) == body["scored"] == body["total_rows"] == 61
    probabilities = [r["fraud_probability"] for r in body["riskiest"]]
    assert len(probabilities) == 20
    assert probabilities == sorted(probabilities, reverse=True)


def test_upload_is_not_saved_to_history(client, txn):
    upload(client, to_csv([txn]))
    assert client.get("/history").json()["total"] == 0


def test_bad_rows_are_reported_by_line_and_the_rest_are_scored(client, txn):
    header, good = to_csv([txn]).strip().split("\r\n")
    lines = [
        header,                                              # line 1
        good,                                                # 2
        good.replace("181.0", "-5", 1),                      # 3 negative amount
        "",                                                  # 4 blank: skipped
        good.replace("TRANSFER", "REFUND"),                  # 5 unknown type
        "1,TRANSFER,181",                                    # 6 too few values
        good.replace("C1231006815", '"C1231006815'),         # 7 stray quote
        good.replace("181.0", "1e39", 1),                    # 8 too large
        ",,,,,,,,",                                          # 9 empty spreadsheet row: skipped
        good,                                                # 10
    ]
    body = upload(client, "\n".join(lines) + "\n").json()
    assert body["scored"] == 2
    assert [e["line"] for e in body["errors"]] == [3, 5, 6, 7, 8]
    assert body["rejected"] == 5 and body["total_rows"] == 7
    assert "amount" in body["errors"][0]["message"]
    assert "type" in body["errors"][1]["message"]

    downloaded = list(csv.DictReader(io.StringIO(body["results_csv"])))
    assert [int(r["line"]) for r in downloaded] == [2, 3, 5, 6, 7, 8, 10]
    assert downloaded[1]["error"] and not downloaded[1]["risk_label"]


def test_file_with_only_bad_rows(client, txn):
    body = upload(client, to_csv([{**txn, "step": 0}])).json()
    assert (body["scored"], body["rejected"], body["riskiest"]) == (0, 1, [])


def test_paysim_extras_column_order_bom_and_windows_line_endings(client, txn):
    columns = [*reversed(COLUMNS), "isFraud", "isFlaggedFraud"]
    text = to_csv([{**txn, "isFraud": 1, "isFlaggedFraud": 0}], columns)
    body = upload(client, b"\xef\xbb\xbf" + text.encode()).json()
    assert body["scored"] == 1
    assert body["riskiest"][0]["fraud_probability"] == client.post("/predict", json=txn).json()["fraud_probability"]


def test_formulas_are_neutralised_in_the_download(client, txn):
    body = upload(client, to_csv([{**txn, "nameOrig": "=1+1"}, {**txn, "nameDest": "@cmd", "amount": -5}])).json()
    downloaded = list(csv.DictReader(io.StringIO(body["results_csv"])))
    assert downloaded[0]["nameOrig"] == "'=1+1"
    assert downloaded[1]["nameDest"] == "'@cmd"
    assert downloaded[1]["amount"] == "-5"  # a negative number is not a formula


@pytest.mark.parametrize("cell", ["a;=1+1", "a\t@cmd", "  =1+1", ";-2+3", "x;y;+z"])
def test_formulas_hidden_behind_spaces_or_other_separators(client, txn, cell):
    # both an accepted row and a rejected one, whose values are copied as they came
    content = to_csv([{**txn, "nameOrig": cell}, {**txn, "nameDest": cell, "amount": -1}])
    text = upload(client, content).json()["results_csv"]
    for delimiter in (",", ";", "\t"):  # however a spreadsheet decides to split it
        for row in csv.reader(io.StringIO(text), delimiter=delimiter):
            for value in row:
                assert value.lstrip()[:1] not in ("=", "+", "@"), (delimiter, value)


@pytest.mark.parametrize("content, words", [
    (b"", "Missing"),
    (b"a,b\n1,2\n", "Missing"),
    ((",".join(COLUMNS) + "\n").encode(), "no rows"),
    ((",".join(COLUMNS) + ",amount\n1\n").encode(), "more than once"),
    ("caf\u00e9".encode("latin-1"), "UTF-8"),
])
def test_unusable_files(client, content, words):
    response = upload(client, content)
    assert response.status_code == 422
    assert words in response.json()["detail"]


def test_row_limit(client, txn):
    header, row = to_csv([txn]).strip().split("\r\n")
    at_limit = upload(client, "\n".join([header] + [row] * MAX_ROWS))
    assert at_limit.json()["scored"] == MAX_ROWS
    over = upload(client, "\n".join([header] + [row] * (MAX_ROWS + 1)))
    assert over.status_code == 422 and "more than 10,000" in over.json()["detail"]


def test_file_size_limit(client):
    assert upload(client, b"x" * (MAX_BYTES + 1)).status_code == 413
