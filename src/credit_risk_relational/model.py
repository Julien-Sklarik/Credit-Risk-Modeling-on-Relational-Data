from __future__ import annotations
from typing import Tuple, Dict, Any, List
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

def split_columns(X: pd.DataFrame):
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    return num_cols, cat_cols

def build_hgb_pipeline(X: pd.DataFrame, class_weight: str | None = None) -> Tuple[Pipeline, Dict[str, List[Any]]]:
    num_cols, cat_cols = split_columns(X)
    hi_card = [c for c in cat_cols if X[c].nunique(dropna=False) > 250]
    cat_cols = [c for c in cat_cols if c not in hi_card]
    X = X.drop(columns=hi_card, errors="ignore")

    for c in cat_cols:
        X[c] = X[c].astype(str)

    num = make_pipeline(SimpleImputer(strategy="median"),
                        StandardScaler(with_mean=True))
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))

    pre = ColumnTransformer([("num", num, num_cols),
                             ("cat", cat, cat_cols)], remainder="drop")

    try:
        model = HistGradientBoostingClassifier(min_samples_leaf=20,
                                               class_weight=class_weight)
    except TypeError:
        model = HistGradientBoostingClassifier(min_samples_leaf=20)

    pipe = Pipeline([("pre", pre), ("model", model)])
    grid = {"model__learning_rate": [0.05, 0.1],
            "model__max_depth": [None, 6, 12]}
    return pipe, grid

def build_lr_baseline(X: pd.DataFrame) -> Pipeline:
    num_cols, cat_cols = split_columns(X)
    low_card = [c for c in cat_cols if X[c].nunique(dropna=False) <= 20]
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(with_mean=True))
    try:
        from sklearn.preprocessing import OneHotEncoder
        cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                            OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False))
    except TypeError:
        from sklearn.preprocessing import OneHotEncoder
        cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                            OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse=False))

    pre = ColumnTransformer([("num", num, num_cols), ("cat", cat, low_card)], remainder="drop")
    lr = LogisticRegression(max_iter=1000, n_jobs=None)
    return Pipeline([("pre", pre), ("model", lr)])
