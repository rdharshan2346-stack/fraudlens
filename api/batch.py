"""Score a CSV of transactions in PaySim column format, in one model call.

Bad rows are reported by line number; the good rows are still scored. Each
physical line is one row (PaySim has no multi-line fields), so a stray quote
spoils only its own line. isFraud, isFlaggedFraud and any other extra columns
are ignored.
"""
import csv
import io

import pandas as pd
from pydantic import ValidationError

from api.schemas import TransactionIn
from src.features import build_features

MAX_ROWS = 10_000
MAX_BYTES = 5 * 1024 * 1024
RISKIEST = 20
COLUMNS = list(TransactionIn.model_fields)


class FileError(Exception):
    """The whole file cannot be used."""


def _fields(line: str) -> list[str]:
    return next(csv.reader([line]), [])


def parse(data: bytes, max_rows: int = MAX_ROWS):
    """Returns (good, bad): [(line, transaction dict)], [(line, raw dict, message)]."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise FileError("The file is not UTF-8 text. Save it as CSV (UTF-8) and try again.") from None
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    try:
        header = [name.strip() for name in _fields(lines[0])]
    except csv.Error:
        raise FileError("The first line is not a CSV header.") from None
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise FileError(f"The first line must name the PaySim columns. Missing: {', '.join(missing)}.")
    repeated = sorted({c for c in COLUMNS if header.count(c) > 1})
    if repeated:
        raise FileError(f"These columns appear more than once: {', '.join(repeated)}.")

    good, bad, rows = [], [], 0
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip(" ,\t"):
            continue  # blank, or the empty rows spreadsheets leave behind
        rows += 1
        if rows > max_rows:
            raise FileError(f"The file has more than {max_rows:,} rows. Split it and upload the parts.")
        try:
            values = _fields(line)
        except csv.Error as error:
            bad.append((number, {}, f"Not valid CSV: {error}"))
            continue
        row = dict(zip(header, values))
        if len(values) != len(header):
            bad.append((number, row, f"Expected {len(header)} values, found {len(values)}."))
            continue
        try:
            good.append((number, TransactionIn.model_validate({c: row[c] for c in COLUMNS}).model_dump()))
        except ValidationError as error:
            message = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in error.errors())
            bad.append((number, row, message))
    if not rows:
        raise FileError("The file has a header but no rows.")
    return good, bad


def feature_matrix(scorer, transactions: list[dict]) -> pd.DataFrame:
    """The same feature building as FraudScorer.build_feature_row, for many rows at once."""
    df = pd.DataFrame(transactions)
    df["type"] = df["type"].astype("category")
    df = build_features(df)
    df["senderDegree"] = 0
    df["receiverDegree"] = 0
    df["repeatLinkCount"] = 1
    return df.reindex(columns=scorer.feature_columns, fill_value=0)


def _safe(value):
    """Stop spreadsheets from running a text cell as a formula.

    Semicolons and tabs are removed first: a spreadsheet that uses them as the
    separator would split the cell and start a new one in the middle of it.
    """
    if not isinstance(value, str):
        return value
    value = value.replace(";", " ").replace("\t", " ")
    if value.lstrip()[:1] in ("=", "+", "-", "@"):
        try:
            float(value)
        except ValueError:
            return "'" + value
    return value


def results_csv(scored: list[dict], bad) -> str:
    out = io.StringIO()
    writer = csv.writer(out, quoting=csv.QUOTE_ALL)
    writer.writerow(["line", *COLUMNS, "fraud_probability", "risk_label", "error"])
    rows = [
        (r["line"], [r["transaction"][c] for c in COLUMNS], r["fraud_probability"], r["risk_label"], "")
        for r in scored
    ] + [(line, [raw.get(c, "") for c in COLUMNS], "", "", message) for line, raw, message in bad]
    for line, values, probability, label, error in sorted(rows, key=lambda r: r[0]):
        writer.writerow([line, *map(_safe, values), probability, label, error])
    return out.getvalue()


def score_file(scorer, data: bytes, max_rows: int = MAX_ROWS) -> dict:
    good, bad = parse(data, max_rows)
    values = scorer.model.predict_proba(feature_matrix(scorer, [t for _, t in good]))[:, 1] if good else []
    scored = [
        {"line": line, "transaction": t, "fraud_probability": float(p), "risk_label": scorer.risk_label_for(float(p))}
        for (line, t), p in zip(good, values)
    ]
    counts = {label: 0 for label in ("high", "medium", "low")}
    for row in scored:
        counts[row["risk_label"]] += 1
    return {
        "total_rows": len(good) + len(bad),
        "scored": len(good),
        "rejected": len(bad),
        "counts": counts,
        "riskiest": sorted(scored, key=lambda r: (-r["fraud_probability"], r["line"]))[:RISKIEST],
        "errors": [{"line": line, "message": message} for line, _, message in bad],
        "results_csv": results_csv(scored, bad),
    }
