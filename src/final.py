"""Phase 1 evaluation: three feature sets x three models.

  A  everything
  B  without the calculated balance features (raw balances still in)
  C  no balance information at all

Protocol
  * Time split by `step`: earliest ~60% of rows train, next ~20% validate, latest ~20% test.
  * Thresholds maximise F1 on validation data, never on test.
  * 5-fold CV runs on the train + validation periods only; inside each fold the
    threshold comes from a 20% slice of that fold's training data.
  * The best set C model is chosen by VALIDATION PR-AUC.

One process per (set, model) keeps memory low:
  python -m src.final --set C --model xgboost
  python -m src.final --collect
Never writes models/best_model.joblib (the API's model).
"""
import argparse
import shutil

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.features import build_features
from src.history import HISTORY_COLUMNS, SAMPLE_PATH
from src.train import MODELS_DIR, RESULTS_DIR, signed_log1p

PARTS_DIR = RESULTS_DIR / "parts"
RAW_BALANCES = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
CALCULATED_BALANCES = ["errorBalanceOrig", "errorBalanceDest", "accountEmptied"]
MODELS = ["logistic_regression", "random_forest", "xgboost"]


def load_sample():
    df = build_features(pd.read_pickle(SAMPLE_PATH))
    df["hour_of_day"] = (df["step"] % 24).astype("int8")
    return df


def feature_columns(df, feature_set):
    common = ["amount", "hour_of_day", "destIsMerchant"]
    common += sorted(c for c in df.columns if c.startswith("type_")) + HISTORY_COLUMNS
    extra = {"A": RAW_BALANCES + CALCULATED_BALANCES, "B": RAW_BALANCES, "C": []}
    return common + extra[feature_set]


def time_split(df):
    """Boolean masks for train / validation / test; no step straddles two splits."""
    t1, t2 = df["step"].quantile([0.6, 0.8], interpolation="lower")
    step = df["step"]
    return step <= t1, (step > t1) & (step <= t2), step > t2


def make_model(name, y_fit):
    if name == "logistic_regression":
        return Pipeline([
            ("log", FunctionTransformer(signed_log1p)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
        ])
    if name == "random_forest":
        return ImbPipeline([
            ("scaler", StandardScaler()),  # so SMOTE neighbours are not decided by amount alone
            ("smote", SMOTE(sampling_strategy=0.1, random_state=42)),
            ("clf", RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42)),
        ])
    return XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        scale_pos_weight=(y_fit == 0).sum() / (y_fit == 1).sum(),
        tree_method="hist", eval_metric="aucpr", random_state=42,
    )


def best_f1_threshold(y, proba):
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.argmax(f1)])


def score(y, proba, threshold):
    tn, fp, fn, tp = confusion_matrix(y, proba >= threshold, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pr_auc": average_precision_score(y, proba),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "threshold": threshold,
    }


def run(feature_set, name):
    df = load_sample()
    cols = feature_columns(df, feature_set)
    X, y = df[cols], df["isFraud"]
    train, val, test = time_split(df)
    rows = []

    model = make_model(name, y[train]).fit(X[train], y[train])
    val_proba = model.predict_proba(X[val])[:, 1]
    threshold = best_f1_threshold(y[val], val_proba)
    rows.append({"eval": "val", **score(y[val], val_proba, threshold)})
    rows.append({"eval": "test", **score(y[test], model.predict_proba(X[test])[:, 1], threshold)})
    if feature_set == "C":
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(
            {"model": model, "model_name": name, "feature_columns": cols, "threshold": threshold},
            MODELS_DIR / f"setC_{name}.joblib",
        )
    del model

    X_dev, y_dev = X[train | val], y[train | val]
    folds = []
    for fit_idx, eval_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(X_dev, y_dev):
        X_fit, X_thr, y_fit, y_thr = train_test_split(
            X_dev.iloc[fit_idx], y_dev.iloc[fit_idx], test_size=0.2,
            stratify=y_dev.iloc[fit_idx], random_state=42,
        )
        model = make_model(name, y_fit).fit(X_fit, y_fit)
        threshold = best_f1_threshold(y_thr, model.predict_proba(X_thr)[:, 1])
        folds.append(score(y_dev.iloc[eval_idx], model.predict_proba(X_dev.iloc[eval_idx])[:, 1], threshold))
        del model
    folds = pd.DataFrame(folds)
    rows.append({"eval": "cv_mean", **folds.mean().to_dict()})
    rows.append({"eval": "cv_std", **folds.std().to_dict()})

    out = pd.DataFrame(rows)
    out.insert(0, "model", name)
    out.insert(0, "set", feature_set)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PARTS_DIR / f"{feature_set}_{name}.csv", index=False)
    print(out.to_string(index=False), flush=True)


def collect():
    df = load_sample()
    for label, mask in zip(("train", "val", "test"), time_split(df)):
        part = df[mask]
        print(f"{label}: steps {part['step'].min()}-{part['step'].max()}, {len(part):,} rows, "
              f"{int(part['isFraud'].sum())} frauds ({part['isFraud'].mean():.4%})")
    final = pd.concat([pd.read_csv(PARTS_DIR / f"{s}_{m}.csv") for s in "ABC" for m in MODELS])
    final.to_csv(RESULTS_DIR / "final.csv", index=False, float_format="%.4f")
    best = final[(final["set"] == "C") & (final["eval"] == "val")].sort_values("pr_auc").iloc[-1]["model"]
    shutil.copy(MODELS_DIR / f"setC_{best}.joblib", MODELS_DIR / "best_model_setC.joblib")
    print(f"best set C model by validation PR-AUC: {best} -> models/best_model_setC.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", dest="feature_set", choices=list("ABC"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
    else:
        run(args.feature_set, args.model)
