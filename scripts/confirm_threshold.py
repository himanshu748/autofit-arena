"""Local transfer check. Never calls a paid service or uses the validation labels to fit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ROOT / "data/telco_churn.csv")
    y = (data.pop("Churn") == "Yes").astype(int).to_numpy()
    data = data.drop(columns="customerID")
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    train, validation = train_test_split(np.arange(len(y)), train_size=1800, test_size=600,
                                         random_state=0, stratify=y)
    test = np.setdiff1d(np.arange(len(y)), np.r_[train, validation])
    assert len(test) == 4643
    fit, _ = train_test_split(train, train_size=900, stratify=y[train], random_state=17)
    numeric = ["MonthlyCharges", "TotalCharges", "tenure", "SeniorCitizen"]
    encoder = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         [col for col in data if col not in numeric]),
    ])
    X = encoder.fit_transform(data.iloc[fit])
    model = TabPFNClassifier(device="cpu", N_ensemble_configurations=3, seed=17)
    model.fit(X, y[fit])
    scores = np.concatenate([model.predict_proba(encoder.transform(data.iloc[chunk]))[:, 1]
                             for chunk in np.array_split(test, 16)])
    truth = y[test]
    prior = float(y[fit].mean())
    result = {"fit":len(fit), "test":len(test), "auc":float(roc_auc_score(truth,scores))}
    for name, threshold in [("default",0.5),("training_prevalence",prior)]:
        predicted = scores >= threshold
        result[name] = {"threshold": threshold,
            "balanced_accuracy":float(balanced_accuracy_score(truth,predicted)),
            "accuracy":float(np.mean(truth==predicted)),
            "tn_fp_fn_tp":confusion_matrix(truth,predicted).ravel().tolist()}
    # Within each class, resample the same rows for both policies.
    rng = np.random.default_rng(17)
    delta = ((scores>=prior)==truth).astype(float) - ((scores>=0.5)==truth)
    samples = np.zeros(5000)
    for label in (0,1):
        part = delta[truth==label]
        for chunk in np.array_split(samples,50):
            chunk += rng.choice(part,(len(chunk),len(part))).mean(axis=1)/2
    result["paired_95_percent_interval"] = np.quantile(samples,[.025,.975]).tolist()
    (ROOT/"results/threshold_transfer.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main()
