from __future__ import annotations
import os
import json
import pathlib
import sys
import pandas as pd

# make src importable without installing the package
THIS_DIR = pathlib.Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_risk_relational.data import load_base, build_relational_matrix
from credit_risk_relational.features import drop_high_nulls_and_constants
from credit_risk_relational.model import build_hgb_pipeline, build_lr_baseline
from credit_risk_relational.eval import choose_cv, grid_search, oof_predict, save_metrics, plot_pr_curve, permutation_importance_df, plot_top_features

def getenv_int(name: str, default: int) -> int:
    v = os.getenv(name)
    return int(v) if v is not None and v.strip() else default

def getenv_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v is not None and v.strip() else default

def main():
    data_dir = getenv_str("DATA_DIR", "")
    if not data_dir or not os.path.exists(data_dir):
        raise FileNotFoundError("Set DATA_DIR to the folder that contains the Home Credit csv files")

    n_scout = getenv_int("N_SCOUT", 50000)
    seed = getenv_int("SEED", 0)
    n_splits = getenv_int("N_SPLITS", 5)
    class_weight = getenv_str("CLASS_WEIGHT", "balanced")
    model_kind = getenv_str("MODEL_KIND", "hgb")

    artifacts = pathlib.Path("artifacts")
    artifacts.mkdir(exist_ok=True, parents=True)

    X_base, y = load_base(data_dir, n_scout=n_scout, seed=seed)
    X_rel = build_relational_matrix(data_dir, X_base)
    X_rel = drop_high_nulls_and_constants(X_rel)

    if model_kind.lower() == "hgb":
        pipe, grid = build_hgb_pipeline(X_rel, class_weight=None if class_weight.lower() == "none" else class_weight)
    else:
        pipe = build_lr_baseline(X_rel)
        grid = {}

    cv, groups = choose_cv(X_rel, y, n_splits=n_splits)
    if grid:
        best, best_params = grid_search(pipe, grid, X_rel, y, cv, groups, scoring="roc_auc")
    else:
        best, best_params = pipe, {}

    res = oof_predict(best, X_rel, y, cv, groups, scoring="roc_auc")
    metrics = res["metrics"]
    print(json.dumps(metrics, indent=2))

    pd.DataFrame({"oof": res["oof"]}).to_csv(artifacts / "oof_predictions.csv", index=False)
    res["fold_df"].to_csv(artifacts / "fold_metrics.csv", index=False)
    save_metrics(metrics, artifacts / "metrics.json")

    plot_pr_curve(y, res["oof"], str(artifacts / "pr_curve.png"))

    splits = list(cv.split(X_rel, y, groups=groups if groups is not None else None))
    tr_last, te_last = splits[-1]
    imp = permutation_importance_df(best, X_rel.iloc[tr_last], y.iloc[tr_last], X_rel.iloc[te_last], y.iloc[te_last], top_k=20)
    imp.to_csv(artifacts / "feature_importance.csv", index=False)

    plot_top_features(imp, str(artifacts / "top_features.png"))

    try:
        import joblib
        joblib.dump(best, artifacts / "model.joblib")
    except Exception as e:
        print("Model save skipped", e)

if __name__ == "__main__":
    main()
