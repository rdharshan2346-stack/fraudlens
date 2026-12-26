"""Ablation: how much of the performance comes from the balance-derived features?

Scenarios (all three models each, same stratified split as train.py):
  full                 - all features incl. graph features
  no_balance           - drop errorBalanceOrig/errorBalanceDest/accountEmptied AND graph features
  no_balance+graph     - drop the balance features, graph features added back
Writes results/ablation.csv.
"""
import pandas as pd

from src.train import LEAKY_FEATURES, RESULTS_DIR, build_models, evaluate, prepare_data

SCENARIOS = {
    "full": dict(drop_features=(), use_graph=True),
    "no_balance": dict(drop_features=LEAKY_FEATURES, use_graph=False),
    "no_balance+graph": dict(drop_features=LEAKY_FEATURES, use_graph=True),
}

if __name__ == "__main__":
    rows = []
    for scen, kw in SCENARIOS.items():
        X_train, X_test, y_train, y_test, cols = prepare_data(**kw)
        print(f"== {scen}: {len(cols)} features")
        for name, model in build_models(y_train).items():
            model.fit(X_train, y_train)
            m, _, _ = evaluate(name, model, X_test, y_test)
            m["scenario"] = scen
            rows.append(m)
            print(m, flush=True)
    out = pd.DataFrame(rows)[["scenario", "model", "precision", "recall", "f1", "pr_auc"]]
    out.to_csv(RESULTS_DIR / "ablation.csv", index=False)
    print(out.to_string(index=False))
