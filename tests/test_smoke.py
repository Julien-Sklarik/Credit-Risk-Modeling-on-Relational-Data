import os
import sys
import pytest

# make src importable without installing the package
import pathlib
THIS_DIR = pathlib.Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
from credit_risk_relational.data import load_base, build_relational_matrix
from credit_risk_relational.features import drop_high_nulls_and_constants
from credit_risk_relational.model import build_hgb_pipeline

@pytest.mark.skipif(not os.getenv("DATA_DIR"), reason="DATA_DIR not set")
def test_small_fit():
    X_base, y = load_base(os.getenv("DATA_DIR"), n_scout=2000, seed=0)
    X_rel = build_relational_matrix(os.getenv("DATA_DIR"), X_base)
    X_rel = drop_high_nulls_and_constants(X_rel)
    pipe, _ = build_hgb_pipeline(X_rel, class_weight="balanced")
    m = pipe.fit(X_rel, y)
    assert hasattr(m, "predict_proba")
