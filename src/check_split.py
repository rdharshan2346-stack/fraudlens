"""Sanity checks that resampling/weighting never touches the test split."""
from src.train import build_models, prepare_data

X_train, X_test, y_train, y_test, _ = prepare_data()
print(f"train {len(y_train)} (fraud {int(y_train.sum())}, {y_train.mean():.4%}); "
      f"test {len(y_test)} (fraud {int(y_test.sum())}, {y_test.mean():.4%})")
print("SMOTE steps:", {n: [s for s, _ in getattr(m, 'steps', [])] for n, m in build_models(y_train).items()})
