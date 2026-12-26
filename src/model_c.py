"""Second and last round on the no-balance model (set C).

    python -m src.model_c tune    # train + validation only: new features, 30 settings, time folds
    python -m src.model_c final   # the one test run (metrics and calibration); refuses to repeat
    python -m src.model_c build   # recreate the model file from the recorded choice; no test rows

"Old" is the Phase 1 model: the same features and XGBoost settings on data/sample.pkl.
"New" adds four past-only features (data/sample_v2.pkl) and tunes XGBoost.
The new model is kept only if it beats the old one on validation AND on the time folds.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from xgboost import XGBClassifier

from src.account_features import ACCOUNT_COLUMNS, SAMPLE_V2_PATH
from src.features import build_features
from src.final import best_f1_threshold, score
from src.history import HISTORY_COLUMNS, SAMPLE_PATH
from src.train import MODELS_DIR, RESULTS_DIR

N_SETTINGS = 30
BASE_COLUMNS = ["amount", "hour_of_day", "destIsMerchant",
                "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"]
OLD_COLUMNS = BASE_COLUMNS + HISTORY_COLUMNS
NEW_COLUMNS = BASE_COLUMNS + ACCOUNT_COLUMNS
OLD_PARAMS = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1,
              "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1, "weight": "balanced"}
SPACE = {
    "n_estimators": [100, 200, 400, 600],
    "max_depth": [3, 4, 5, 6, 8, 10],
    "learning_rate": [0.02, 0.05, 0.1, 0.2],
    "min_child_weight": [1, 5, 20, 50],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [1, 5, 20],
    "weight": ["none", "sqrt", "balanced"],  # how much extra weight frauds get
}
BANDS = [0.0, 0.01, 0.1, 0.3, 0.7, 1.0000001]
MODEL_PATH = MODELS_DIR / "model_c_v2.joblib"


def split_steps(step):
    t1, t2 = step.quantile([0.6, 0.8], interpolation="lower")
    return int(t1), int(t2)


def load(path, with_test):
    """Sample with model columns. Without the test period it is dropped right here."""
    df = pd.read_pickle(path)
    t1, t2 = split_steps(df["step"])
    if not with_test:
        df = df[df["step"] <= t2]
    hour = (df["step"] % 24).astype("int8")
    for column in ("nameOrig", "nameDest"):
        df[column] = df[column].astype("string")
    df = df.assign(hour_of_day=hour, destIsMerchant=df["nameDest"].str.startswith("M").astype("int8"))
    for column in BASE_COLUMNS:
        if column.startswith("type_"):
            df[column] = (df["type"] == column[5:]).astype("int8")
    return df, t1, t2


def make_model(params, y_fit):
    params = dict(params)
    ratio = (y_fit == 0).sum() / (y_fit == 1).sum()
    weight = {"none": 1.0, "sqrt": float(np.sqrt(ratio)), "balanced": float(ratio)}[params.pop("weight")]
    return XGBClassifier(**params, scale_pos_weight=weight, tree_method="hist",
                         eval_metric="aucpr", random_state=42)


def settings():
    """The old setting plus 29 seeded random ones."""
    rng = np.random.default_rng(42)
    chosen = [OLD_PARAMS]
    while len(chosen) < N_SETTINGS:
        params = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        if params not in chosen:
            chosen.append(params)
    return chosen


def validate(df, columns, params, t1):
    train, val = df["step"] <= t1, df["step"] > t1
    y = df["isFraud"]
    model = make_model(params, y[train]).fit(df.loc[train, columns], y[train])
    proba = model.predict_proba(df.loc[val, columns])[:, 1]
    threshold = best_f1_threshold(y[val], proba)
    return score(y[val], proba, threshold)


def time_folds(df, columns, params):
    """Four expanding-window folds inside train + validation: fit on the past, score the next block."""
    edges = df["step"].quantile([0.2, 0.4, 0.6, 0.8, 1.0], interpolation="lower").astype(int).tolist()
    y = df["isFraud"]
    scores = []
    for start, end in zip(edges[:-1], edges[1:]):
        fit, held = df["step"] <= start, (df["step"] > start) & (df["step"] <= end)
        model = make_model(params, y[fit]).fit(df.loc[fit, columns], y[fit])
        scores.append(average_precision_score(y[held], model.predict_proba(df.loc[held, columns])[:, 1]))
    return scores


def tune():
    old, t1, t2 = load(SAMPLE_PATH, with_test=False)
    new, *_ = load(SAMPLE_V2_PATH, with_test=False)
    print(f"train steps <= {t1}, validation {t1 + 1}-{t2}; test rows are not loaded", flush=True)

    rows = []
    for i, params in enumerate(settings()):
        result = validate(new, NEW_COLUMNS, params, t1)
        rows.append({"setting": i, **params, "val_pr_auc": result["pr_auc"], "val_f1": result["f1"]})
        print(f"setting {i:2d}  val PR-AUC {result['pr_auc']:.4f}  {params}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "model_c_tuning.csv", index=False, float_format="%.4f")
    best = settings()[int(max(rows, key=lambda r: r["val_pr_auc"])["setting"])]

    candidates = [
        ("old features, old settings", old, OLD_COLUMNS, OLD_PARAMS),
        ("new features, old settings", new, NEW_COLUMNS, OLD_PARAMS),
        ("new features, tuned settings", new, NEW_COLUMNS, best),
        ("old features, tuned settings", old, OLD_COLUMNS, best),  # shows what the features add
    ]
    table = []
    for name, data, columns, params in candidates:
        result = validate(data, columns, params, t1)
        folds = time_folds(data, columns, params)
        table.append({
            "model": name, "val_pr_auc": result["pr_auc"], "val_precision": result["precision"],
            "val_recall": result["recall"], "val_f1": result["f1"],
            **{f"fold{k}_pr_auc": v for k, v in enumerate(folds, 1)},
            "fold_mean": np.mean(folds), "fold_std": np.std(folds, ddof=1),
        })
        print(table[-1], flush=True)
    table = pd.DataFrame(table)
    table.to_csv(RESULTS_DIR / "model_c_selection.csv", index=False, float_format="%.4f")

    old_row, new_row = table.iloc[0], table.iloc[2]
    keep = bool(new_row["val_pr_auc"] > old_row["val_pr_auc"] and new_row["fold_mean"] > old_row["fold_mean"])
    choice = {"keep_new": keep, "params": best if keep else OLD_PARAMS,
              "features": "new" if keep else "old"}
    (RESULTS_DIR / "model_c_choice.json").write_text(json.dumps(choice, indent=1, default=int) + "\n")
    print("choice:", choice)


def calibrator(method, margin, y):
    """A function margin -> probability, fitted on the given rows only."""
    if method == "platt":
        fit = LogisticRegression(C=1e6, max_iter=1000).fit(margin.reshape(-1, 1), y)
        return lambda m: fit.predict_proba(m.reshape(-1, 1))[:, 1]
    fit = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(margin, y)
    return fit.predict


def reliability(y, probability):
    band = np.digitize(probability, BANDS[1:-1])
    return [
        {"low": BANDS[b], "high": min(BANDS[b + 1], 1), "rows": int((band == b).sum()),
         "predicted": float(probability[band == b].mean()) if (band == b).any() else 0.0,
         "observed": float(y[band == b].mean()) if (band == b).any() else 0.0}
        for b in range(len(BANDS) - 1)
    ]


def fit_chosen(df, t1, t2):
    """The chosen model, fitted on train, with its threshold taken from validation."""
    choice = json.loads((RESULTS_DIR / "model_c_choice.json").read_text())
    columns = NEW_COLUMNS if choice["features"] == "new" else OLD_COLUMNS
    train, val = df["step"] <= t1, (df["step"] > t1) & (df["step"] <= t2)
    model = make_model(choice["params"], df.loc[train, "isFraud"]).fit(df.loc[train, columns], df.loc[train, "isFraud"])
    threshold = best_f1_threshold(df.loc[val, "isFraud"], model.predict_proba(df.loc[val, columns])[:, 1])
    return model, columns, threshold


def save(model, columns, threshold):
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "model_name": "xgboost", "feature_columns": columns,
                 "threshold": threshold}, MODEL_PATH)


def build():
    df, t1, t2 = load(SAMPLE_V2_PATH, with_test=False)
    model, columns, threshold = fit_chosen(df, t1, t2)
    save(model, columns, threshold)
    print(f"saved {MODEL_PATH} (threshold {threshold:.6f})")


def final():
    test_path = RESULTS_DIR / "model_c_test.csv"
    if test_path.exists():
        raise SystemExit(f"{test_path} exists: the test set is evaluated once. Not running again.")
    df, t1, t2 = load(SAMPLE_V2_PATH, with_test=True)
    train, val, test = df["step"] <= t1, (df["step"] > t1) & (df["step"] <= t2), df["step"] > t2
    y = df["isFraud"].to_numpy()

    model, columns, threshold = fit_chosen(df, t1, t2)
    margin = model.predict(df.loc[:, columns], output_margin=True).astype("float64")

    # Calibration method: fit on the earlier half of validation, compare log loss on the later half.
    middle = df.loc[val, "step"].median()
    early, late = val & (df["step"] <= middle), val & (df["step"] > middle)
    losses = {
        method: log_loss(y[late], np.clip(calibrator(method, margin[early], y[early])(margin[late]), 1e-7, 1 - 1e-7))
        for method in ("platt", "isotonic")
    }
    method = min(losses, key=losses.get)
    calibrate = calibrator(method, margin[val], y[val])
    print(f"calibration method {method} (later-half log loss {losses})", flush=True)

    # Pass rule, fixed before looking at test:
    #   total predicted frauds within 0.8-1.25x of actual, and every probability band
    #   with 50+ rows within 0.10 of its observed fraud rate.
    rows, bands = [], []
    for name, mask in (("val", val), ("test", test)):
        proba = model.predict_proba(df.loc[mask, columns])[:, 1]
        calibrated = calibrate(margin[mask])
        rel = reliability(y[mask], calibrated)
        ratio = calibrated.sum() / y[mask].sum()
        gap = max((abs(r["predicted"] - r["observed"]) for r in rel if r["rows"] >= 50), default=0.0)
        rows.append({
            "eval": name, **score(y[mask], proba, threshold), "fraud_rate": y[mask].mean(),
            "predicted_over_actual": ratio, "worst_band_gap": gap,
            "brier": brier_score_loss(y[mask], calibrated), "calibration": method,
        })
        bands += [{"eval": name, **r} for r in rel]
    out = pd.DataFrame(rows)
    out.to_csv(test_path, index=False, float_format="%.6f")
    pd.DataFrame(bands).to_csv(RESULTS_DIR / "model_c_reliability.csv", index=False, float_format="%.6f")
    held = bool(0.8 <= rows[1]["predicted_over_actual"] <= 1.25 and rows[1]["worst_band_gap"] <= 0.10)

    save(model, columns, threshold)
    print(out.to_string(index=False))
    print(pd.DataFrame(bands).to_string(index=False))
    print(f"calibration held on test: {held}; saved {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "final", "build"])
    {"tune": tune, "final": final, "build": build}[parser.parse_args().stage]()
