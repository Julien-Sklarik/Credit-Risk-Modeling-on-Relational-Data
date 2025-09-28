from __future__ import annotations
import os
import sys
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.base import clone

# make src importable without installing the package
import pathlib
THIS_DIR = pathlib.Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_risk_relational.data import load_base, build_relational_matrix
from credit_risk_relational.features import drop_high_nulls_and_constants
from credit_risk_relational.model import build_lr_baseline

def main():
    data_dir = os.getenv("DATA_DIR", "")
    if not data_dir or not os.path.exists(data_dir):
        raise FileNotFoundError("Set DATA_DIR to the folder that contains the Home Credit csv files")

    X_base, y = load_base(data_dir, n_scout=50000, seed=0)
    X_rel = build_relational_matrix(data_dir, X_base)
    X_rel = drop_high_nulls_and_constants(X_rel)

    pipe = build_lr_baseline(X_rel)
    cv = StratifiedKFold(n_splits=5, shuffle=False)
    oof = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X_rel, y):
        m = clone(pipe).fit(X_rel.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(X_rel.iloc[te])[:, 1]
    print("Baseline LR OOF AUC", roc_auc_score(y, oof), "OOF PR AUC", average_precision_score(y, oof))

if __name__ == "__main__":
    main()
