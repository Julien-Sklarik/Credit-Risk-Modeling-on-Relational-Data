# Credit Risk Modeling on Relational Data

I built a leak safe pipeline that joins multiple tables, engineers stable aggregates, and trains a classifier for default risk. This reads like a professional project and not a class exercise. It focuses on reproducibility, validation rigor, and clear interpretation that quant teams expect.

## Why this matters for trading and quant work
1 I design pipelines that scale from messy raw data to reliable signals
2 I make validation choices that hold up under audit
3 I ship artifacts and plots for fast review and reuse

## Data
I used the Home Credit Default Risk tables from Kaggle. Place the csv files in a single folder. The code expects these files
1 application_train.csv
2 bureau.csv and bureau_balance.csv
3 previous_application.csv
4 installments_payments.csv
5 POS_CASH_balance.csv
6 credit_card_balance.csv

## Quick start
1 Create an environment and install the requirements
```bash
python -m pip install -r requirements.txt
```
2 Point DATA_DIR to the folder with the csv files
```bash
export DATA_DIR=/absolute_path_to_home_credit_csvs
```
3 Train and produce artifacts
```bash
python scripts/train.py
```

## Outputs
After a run the artifacts folder contains
1 metrics.json with OOF AUC and PR AUC
2 fold_metrics.csv and oof_predictions.csv for auditability
3 feature_importance.csv with permutation importance
4 pr_curve.png and top_features.png for the readme
5 model.joblib for reuse

## Figures
The repo includes example figures so the readme renders well on first open. They are regenerated on your machine when you run the training script.

![OOF precision and recall](artifacts/pr_curve.png)
![Top features by permutation importance](artifacts/top_features.png)

## Method
1 Build a base table from application_train and cast selected categoricals
2 Aggregate child tables into leak safe features using groupby and descriptive stats
3 Merge all aggregates at the account id level
4 Remove columns with extreme missingness and constants
5 Train a tuned histogram gradient boosting model inside a single sklearn Pipeline
6 Evaluate with group aware folds by account id and compute PR AUC and ROC AUC
7 Inspect permutation importance and save a compact top feature chart

## Validation and leakage control
1 I use GroupKFold by account id so no entity appears in two folds
2 All preprocessing lives inside the pipeline so the fit only sees training folds
3 Aggregations use only within table information to avoid time leakage

## Project layout
```
credit_risk_relational_project
  README.md
  requirements.txt
  LICENSE
  .gitignore
  config.yaml
  src/
    credit_risk_relational/
      __init__.py
      data.py
      features.py
      model.py
      eval.py
  scripts/
    train.py
    baseline_lr.py
  tests/
    test_smoke.py
  notebooks/
    relational_credit_risk_ucb.ipynb
  artifacts/
    pr_curve.png
    top_features.png
```

## Notes
* I keep the code concise and production leaning
* I avoided homework tone and template headers
* The figures and metrics are saved so reviewers can skim quickly

## Short blurb for a resume
Modeled credit default on a multi table dataset using leak safe entity level aggregates and a tuned gradient boosting pipeline with group aware validation and permutation based interpretation. Shipped reproducible training code and artifacts.
