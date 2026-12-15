from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/home/ubuntu/kaggle/s6e12")
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

TARGET = "attrition"
DROP = {"id", TARGET}


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = train[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    X = train.drop(columns=list(DROP))
    X_test = test.drop(columns=["id"])
    cat_cols = X.select_dtypes(include=["object", "bool"]).columns.tolist()
    for col in cat_cols:
        combined = pd.concat([X[col], X_test[col]], axis=0).astype("category")
        cats = combined.cat.categories
        X[col] = pd.Categorical(X[col], categories=cats)
        X_test[col] = pd.Categorical(X_test[col], categories=cats)
    return X, X_test, y


def fit(X: pd.DataFrame, y: pd.Series, seed: int = 0) -> tuple[lgb.Booster, float]:
    x_train, x_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.15, random_state=seed, stratify=y
    )
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 96,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 3,
        "lambda_l2": 2.0,
        "verbose": -1,
        "n_jobs": 8,
        "seed": seed,
    }
    train_set = lgb.Dataset(x_train, y_train)
    valid_set = lgb.Dataset(x_valid, y_valid, reference=train_set)
    model = lgb.train(
        params,
        train_set,
        num_boost_round=2000,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(150, verbose=False)],
    )
    pred = model.predict(x_valid, num_iteration=model.best_iteration)
    auc = roc_auc_score(y_valid, pred)
    print(f"validation_auc={auc:.6f} best_iteration={model.best_iteration}")
    return model, auc


def main() -> None:
    X, x_test, y = load()
    model, auc = fit(X, y)
    final = lgb.train(
        model.params,
        lgb.Dataset(X, y),
        num_boost_round=model.best_iteration,
    )
    test = pd.read_csv(DATA / "test.csv", usecols=["id"])
    pred = final.predict(x_test)
    out = pd.DataFrame({"id": test["id"], "attrition": pred})
    out.to_csv(OUT / "kaggle_lightgbm_submission.csv", index=False)
    pd.DataFrame(
        [{"validation_auc": auc, "best_iteration": model.best_iteration, "rows": len(X), "test_rows": len(x_test)}]
    ).to_csv(OUT / "kaggle_lightgbm_metrics.csv", index=False)
    print(out.head().to_string(index=False))
    print(f"wrote {OUT / 'kaggle_lightgbm_submission.csv'}")


if __name__ == "__main__":
    main()
