"""Train and compare fraud models: logistic regression, random forest, XGBoost.

Each model handles the ~0.13% fraud class imbalance differently, to compare
the two standard approaches side by side:
  - Logistic Regression: class_weight="balanced"
  - Random Forest:       SMOTE oversampling of the minority class (via an
                          imbalanced-learn pipeline, so resampling only ever
                          touches the training fold)
  - XGBoost:              scale_pos_weight (its native class-weight knob)

Because fraud is rare, PR-AUC (average precision) is the primary ranking
metric here, not accuracy or ROC-AUC, which are misleadingly optimistic
under heavy class imbalance.
"""
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    precision_recall_curve,
    PrecisionRecallDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.data import clean_data, load_stratified_sample, stratified_split
from src.features import build_features, get_feature_columns
from src.graph_features import GRAPH_FEATURE_COLUMNS, fit_transform_graph_features

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


# Features that encode PaySim's balance-conservation invariant (and so can leak the label).
LEAKY_FEATURES = ["errorBalanceOrig", "errorBalanceDest", "accountEmptied"]


def prepare_data(drop_features=(), use_graph=True):
    df = clean_data(load_stratified_sample())
    df = build_features(df)
    train_df, test_df = stratified_split(df)
    train_df, test_df = fit_transform_graph_features(train_df, test_df)

    feature_cols = [c for c in get_feature_columns(train_df) if c not in drop_features]
    if use_graph:
        feature_cols += GRAPH_FEATURE_COLUMNS
    X_train, y_train = train_df[feature_cols], train_df["isFraud"]
    X_test, y_test = test_df[feature_cols], test_df["isFraud"]
    return X_train, X_test, y_train, y_test, feature_cols


def drop_graph_columns(X):
    """LR only: graph features are computed in-sample for train rows (each row
    counts itself) but out-of-sample for test rows, a shift that a linear model
    extrapolates badly on (it flagged ~19% of test rows). Trees are unaffected."""
    return X.drop(columns=GRAPH_FEATURE_COLUMNS, errors="ignore")


def signed_log1p(X):
    """Compress heavy-tailed money columns (up to ~1e8) so a linear model's scores don't saturate."""
    X = np.asarray(X, dtype="float64")
    return np.sign(X) * np.log1p(np.abs(X))


class ThresholdedClassifier(BaseEstimator, ClassifierMixin):
    """Wraps a classifier and picks the F1-maximising decision threshold on a
    stratified validation split carved out of the *training* data only.
    The test split is never used for fitting or threshold selection.
    """

    def __init__(self, base, val_size=0.2, random_state=42):
        self.base = base
        self.val_size = val_size
        self.random_state = random_state

    def fit(self, X, y):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.val_size, stratify=y, random_state=self.random_state
        )
        self.model_ = clone(self.base).fit(X_fit, y_fit)
        prec, rec, thr = precision_recall_curve(y_val, self.model_.predict_proba(X_val)[:, 1])
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        self.threshold_ = float(thr[np.argmax(f1)])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold_).astype(int)


def build_models(y_train):
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos

    models = {
        # signed-log1p + scaler + class weights, no SMOTE; threshold tuned for F1 on a validation split.
        "logistic_regression": ThresholdedClassifier(Pipeline([
            ("drop_graph", FunctionTransformer(drop_graph_columns)),
            ("log", FunctionTransformer(signed_log1p)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ])),
        "random_forest": ImbPipeline([
            ("smote", SMOTE(sampling_strategy=0.1, random_state=42)),
            ("clf", RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=42)),
        ]),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="aucpr",
            random_state=42,
        ),
    }
    return models


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "pr_auc": average_precision_score(y_test, y_proba),
    }, y_pred, y_proba


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    print("Loading data and building features...")
    X_train, X_test, y_train, y_test, feature_cols = prepare_data()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, fraud rate (train): {y_train.mean():.4%}")

    models = build_models(y_train)
    rows = []
    pr_fig, pr_ax = plt.subplots(figsize=(7, 6))

    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        metrics, y_pred, y_proba = evaluate(name, model, X_test, y_test)
        metrics["train_seconds"] = round(elapsed, 1)
        rows.append(metrics)
        print(f"{name}: {metrics}")

        PrecisionRecallDisplay.from_predictions(y_test, y_proba, name=name, ax=pr_ax)

        cm_fig, cm_ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=["legit", "fraud"], ax=cm_ax, cmap="Blues"
        )
        cm_ax.set_title(f"Confusion matrix — {name}")
        cm_fig.tight_layout()
        cm_fig.savefig(RESULTS_DIR / f"confusion_matrix_{name}.png", dpi=150)
        plt.close(cm_fig)

    pr_ax.set_title("Precision-Recall curves")
    pr_fig.tight_layout()
    pr_fig.savefig(RESULTS_DIR / "pr_curve.png", dpi=150)
    plt.close(pr_fig)

    results_df = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    results_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("\n", results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = models[best_name]
    joblib.dump(
        {"model": best_model, "model_name": best_name, "feature_columns": feature_cols},
        MODELS_DIR / "best_model.joblib",
    )
    print(f"\nBest model: {best_name} -> models/best_model.joblib")


if __name__ == "__main__":
    main()
