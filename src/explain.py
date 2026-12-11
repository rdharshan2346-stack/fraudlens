"""SHAP explainability plots for the best saved model.

Uses shap.TreeExplainer when the model is tree-based (random forest or
XGBoost, which is what train.py will pick in practice since both dominate
logistic regression on PR-AUC) and falls back to a general, slower
model-agnostic Explainer otherwise, so this script still works if a future
run picks a different winner.
"""
import joblib
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.train import RESULTS_DIR, MODELS_DIR, prepare_data

SHAP_SAMPLE_SIZE = 2000


def unwrap_classifier(model):
    """Pull the fitted estimator out of a sklearn/imblearn Pipeline, if any."""
    if hasattr(model, "named_steps"):
        return model.named_steps["clf"]
    return model


def main():
    # best_model.joblib is produced locally by train.py in this same project,
    # never from an untrusted/external source, so unpickling it here is safe.
    bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    model, model_name, feature_cols = bundle["model"], bundle["model_name"], bundle["feature_columns"]
    print(f"Explaining best model: {model_name}")

    _, X_test, _, _, _ = prepare_data()
    X_sample = X_test[feature_cols].sample(n=min(SHAP_SAMPLE_SIZE, len(X_test)), random_state=42)

    classifier = unwrap_classifier(model)

    if isinstance(classifier, (RandomForestClassifier, XGBClassifier)):
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_sample)
        # Tree SHAP for binary classifiers returns a 3D array or a list of two
        # 2D arrays depending on the model; always take the "fraud" class.
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
    else:
        explainer = shap.Explainer(classifier.predict_proba, X_sample)
        shap_values = explainer(X_sample)[:, :, 1].values

    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved results/shap_summary.png and results/shap_bar.png")


if __name__ == "__main__":
    main()
