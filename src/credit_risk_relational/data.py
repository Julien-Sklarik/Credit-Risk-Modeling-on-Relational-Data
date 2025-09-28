from __future__ import annotations
import os
import pandas as pd
from .features import downcast_df, agg_numeric, agg_categorical, safe_merge

KEY_CURR = "SK_ID_CURR"
KEY_BUREAU = "SK_ID_BUREAU"

def load_base(data_dir: str, n_scout: int | None = None, seed: int = 0):
    app = pd.read_csv(os.path.join(data_dir, "application_train.csv"))
    y = app["TARGET"].astype(int)
    X = app.drop(columns=["TARGET"], errors="ignore")
    if n_scout is not None and n_scout < len(X):
        idx = pd.Series(range(len(X))).sample(n=n_scout, random_state=seed).sort_values().values
        X = X.iloc[idx].reset_index(drop=True)
        y = y.iloc[idx].reset_index(drop=True)
    for c in ["CODE_GENDER","FLAG_OWN_CAR","FLAG_OWN_REALTY","NAME_EDUCATION_TYPE",
              "NAME_FAMILY_STATUS","NAME_HOUSING_TYPE","OCCUPATION_TYPE","ORGANIZATION_TYPE",
              "WEEKDAY_APPR_PROCESS_START","NAME_INCOME_TYPE","FONDKAPREMONT_MODE",
              "HOUSETYPE_MODE","WALLSMATERIAL_MODE","EMERGENCYSTATE_MODE"]:
        if c in X.columns:
            X[c] = X[c].astype("category")
    X = downcast_df(X)
    return X, y

def build_relational_matrix(data_dir: str, X_base: pd.DataFrame) -> pd.DataFrame:
    bureau = pd.read_csv(os.path.join(data_dir, "bureau.csv"))
    bureau_balance = pd.read_csv(os.path.join(data_dir, "bureau_balance.csv"))
    bb_num = agg_numeric(bureau_balance, key=KEY_BUREAU, prefix="bb_num")
    bb_cat = agg_categorical(bureau_balance, key=KEY_BUREAU, prefix="bb_cat")
    bureau_bb = safe_merge(bureau, safe_merge(bb_num, bb_cat, on=KEY_BUREAU), on=KEY_BUREAU)
    b_num = agg_numeric(bureau_bb, key=KEY_CURR, prefix="bureau_num")
    b_cat = agg_categorical(bureau_bb, key=KEY_CURR, prefix="bureau_cat")
    agg_bureau = safe_merge(b_num, b_cat, on=KEY_CURR)

    prev = pd.read_csv(os.path.join(data_dir, "previous_application.csv"))
    p_num = agg_numeric(prev, key=KEY_CURR, prefix="prev_num")
    p_cat = agg_categorical(prev, key=KEY_CURR, prefix="prev_cat")
    agg_prev = safe_merge(p_num, p_cat, on=KEY_CURR)

    inst = pd.read_csv(os.path.join(data_dir, "installments_payments.csv"))
    agg_inst = agg_numeric(inst, key=KEY_CURR, prefix="inst_num")

    pos = pd.read_csv(os.path.join(data_dir, "POS_CASH_balance.csv"))
    agg_pos = agg_numeric(pos, key=KEY_CURR, prefix="pos_num")

    ccb = pd.read_csv(os.path.join(data_dir, "credit_card_balance.csv"))
    agg_ccb = agg_numeric(ccb, key=KEY_CURR, prefix="ccb_num")

    X_rel = X_base[[KEY_CURR]].copy()
    for block in [agg_bureau, agg_prev, agg_inst, agg_pos, agg_ccb]:
        X_rel = safe_merge(X_rel, block, on=KEY_CURR)
    X_rel = safe_merge(X_rel, X_base, on=KEY_CURR)
    return X_rel
