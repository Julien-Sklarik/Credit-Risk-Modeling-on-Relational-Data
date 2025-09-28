from __future__ import annotations
import json
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, GroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc
from sklearn.base import clone
from sklearn.inspection import permutation_importance

def choose_cv(X: pd.DataFrame, y: pd.Series, n_splits: int) -> Tuple[Any, Any]:
    if "SK_ID_CURR" in X.columns:
        cv = GroupKFold(n_splits=n_splits)
        groups = X["SK_ID_CURR"]
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=False)
        groups = None
    return cv, groups

def grid_search(pipe, grid, X, y, cv, groups, scoring="roc_auc"):
    gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=1, verbose=1)
    gs.fit(X, y, groups=groups if groups is not None else None)
    return gs.best_estimator_, gs.best_params_

def oof_predict(best, X, y, cv, groups, scoring="roc_auc") -> Dict[str, Any]:
    oof = np.zeros(len(y), dtype=float)
    rows = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups=groups), start=1):
        m = clone(best).fit(X.iloc[tr], y.iloc[tr])
        if hasattr(m.named_steps["model"], "predict_proba"):
            proba = m.predict_proba(X.iloc[te])[:, 1]
        else:
            proba = m.decision_function(X.iloc[te])
        oof[te] = proba
        rows.append({
            "fold": k,
            "n_train": int(len(tr)),
            "n_valid": int(len(te)),
            "AUC": float(roc_auc_score(y.iloc[te], proba)),
            "PR_AUC": float(average_precision_score(y.iloc[te], proba))
        })
    fold_df = pd.DataFrame(rows)
    metrics = {
        "oof_auc": float(roc_auc_score(y, oof)),
        "oof_pr_auc": float(average_precision_score(y, oof)),
        "per_fold": rows
    }
    return {"oof": oof, "fold_df": fold_df, "metrics": metrics}

def save_metrics(metrics: Dict[str, Any], path: str):
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)

def plot_pr_curve(y: pd.Series, oof: np.ndarray, out_png: str):
    prec, rec, _ = precision_recall_curve(y, oof)
    score = auc(rec, prec)
    plt.figure()
    plt.plot(rec, prec)
    plt.title(f"OOF Precision and Recall   PR AUC {score:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def permutation_importance_df(model, X_tr, y_tr, X_te, y_te, top_k: int = 20) -> pd.DataFrame:
    final_model = clone(model).fit(X_tr, y_tr)
    try:
        feat_names = final_model.named_steps["pre"].get_feature_names_out()
    except Exception:
        feat_names = np.array([*(f"num__{c}" for c in X_tr.select_dtypes(include=["number","bool"]).columns),
                               *(f"cat__{c}" for c in X_tr.select_dtypes(exclude=["number","bool"]).columns)])
    r = permutation_importance(final_model, X_te, y_te, scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=feat_names).sort_values(ascending=False)
    return imp.head(top_k).rename("importance").reset_index(names="feature")

def plot_top_features(imp_df: pd.DataFrame, out_png: str):
    plt.figure(figsize=(8, 6))
    y = np.arange(len(imp_df))
    plt.barh(y, imp_df["importance"].values)
    plt.yticks(y, imp_df["feature"].values)
    plt.gca().invert_yaxis()
    plt.title("Top features by permutation importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
