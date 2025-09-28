from __future__ import annotations
import pandas as pd
import numpy as np

AGG_NUM_FUNCS = ["mean", "std", "min", "max", "sum"]
AGG_CAT_FUNCS = ["nunique"]

def downcast_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.select_dtypes(include=["float64"]).columns:
        out[c] = pd.to_numeric(out[c], downcast="float")
    for c in out.select_dtypes(include=["int64", "int32"]).columns:
        out[c] = pd.to_numeric(out[c], downcast="integer")
    return out

def agg_numeric(df: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    num_cols = [c for c in num_cols if c != key]
    if not num_cols:
        return df[[key]].drop_duplicates()
    grouped = df.groupby(key)[num_cols].agg(AGG_NUM_FUNCS)
    grouped.columns = [f"{prefix}__{c}__{fn}" for c, fn in grouped.columns]
    grouped = grouped.reset_index()
    cnt = df.groupby(key).size().rename(f"{prefix}__rowcount").reset_index()
    return grouped.merge(cnt, on=key, how="left")

def agg_categorical(df: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    cat_cols = df.select_dtypes(exclude=["number"]).columns.tolist()
    if not cat_cols:
        return df[[key]].drop_duplicates()
    grouped = df.groupby(key)[cat_cols].agg(AGG_CAT_FUNCS)
    grouped.columns = [f"{prefix}__{c}__nunique" for c in grouped.columns]
    return grouped.reset_index()

def safe_merge(left: pd.DataFrame, right: pd.DataFrame, on: str, how: str = "left") -> pd.DataFrame:
    if right is None or len(right) == 0:
        return left
    return left.merge(right, on=on, how=how)

def drop_high_nulls_and_constants(X: pd.DataFrame, miss_thr: float = 0.95) -> pd.DataFrame:
    null_frac = X.isna().mean()
    drop_miss = null_frac[null_frac > miss_thr].index.tolist()
    nunique = X.nunique(dropna=False)
    drop_const = nunique[nunique <= 1].index.tolist()
    to_drop = sorted(set(drop_miss + drop_const))
    return X.drop(columns=to_drop, errors="ignore")
