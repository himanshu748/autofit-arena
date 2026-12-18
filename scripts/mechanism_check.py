"""Is the Arena's winning move a property of the data or of TabPFN? (no TabPFN calls)

The Arena's best experiment only switched on probability balancing. If the gain comes
from Telco's class imbalance (about 26% churners), a different model should show the
same jump when it is told to balance classes. This trains LightGBM with and without
class balancing on the same 1,800 / 600 split procedure the Arena uses, over five seeds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path, target: str) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(path)
    y = (frame[target].astype(str) == "Yes").astype(int)
    X = frame.drop(columns=[target, "customerID"], errors="ignore")
    if "TotalCharges" in X:
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = X[col].astype("category")
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "telco_churn.csv"))
    parser.add_argument("--target", default="Churn")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", default=str(ROOT / "results" / "mechanism_check.csv"))
    args = parser.parse_args()
    X, y = load(Path(args.data), args.target)
    rows = []
    for seed in args.seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, train_size=1800, test_size=600, random_state=seed, stratify=y
        )
        for balanced in (False, True):
            model = lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=15,
                class_weight="balanced" if balanced else None,
                random_state=seed,
                verbose=-1,
            )
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            rows.append(
                {
                    "seed": seed,
                    "class_balancing": balanced,
                    "balanced_accuracy": balanced_accuracy_score(y_te, (proba >= 0.5).astype(int)),
                    "roc_auc": roc_auc_score(y_te, proba),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.groupby("class_balancing")[["balanced_accuracy", "roc_auc"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
