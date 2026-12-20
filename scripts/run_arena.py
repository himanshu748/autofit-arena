from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import tabpfn_client
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tabpfn_client import TabPFNClassifier
from tabpfn_client.service_wrapper import ServiceClient

from autofit_arena import ExperimentSpec, HuggingFaceChat, apply_transform, propose_experiment
from autofit_arena.core import OpenAIPlanner, fallback_experiment, select_features

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "docs" / "assets"
RESULTS.mkdir(exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)


def usage_now() -> float | None:
    try:
        response = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
        return float(response["current_usage"])
    except Exception:  # noqa: BLE001
        return None


def positive_index(labels: list[Any]) -> int:
    for i, label in enumerate(labels):
        if str(label).lower() in {"yes", "true", "1", "positive", "churn"}:
            return i
    return len(labels) - 1


def split_data(frame, target, train_rows, test_rows, seed):
    labels = frame[target]
    if not (0 < test_rows < len(frame) and train_rows > 0):
        raise ValueError("Use positive train and validation sizes with room for both")
    train, test, y_train, y_test = train_test_split(
        frame.drop(columns=[target]), labels,
        train_size=min(train_rows, len(frame)-test_rows), test_size=test_rows,
        random_state=seed, stratify=labels if labels.nunique()>1 else None,
    )

    for col in train:
        if train[col].dtype == object or pd.api.types.is_string_dtype(train[col].dtype):
            converted = pd.to_numeric(train[col], errors="coerce")
            if converted.notna().mean() > 0.9:
                train[col] = converted
                test[col] = pd.to_numeric(test[col], errors="coerce")
    return train, test, y_train, y_test


def evaluate_spec(
    frame: pd.DataFrame,
    target: str,
    spec: ExperimentSpec,
    train_rows: int,
    test_rows: int,
    seed: int,
) -> dict[str, Any]:
    X_train, X_test, y_train, y_test = split_data(frame, target, train_rows, test_rows, seed)
    X_test = apply_transform(X_test, spec.transform, reference=X_train)
    X_train = apply_transform(X_train, spec.transform)
    X_train = select_features(X_train, y_train, spec.max_features)
    X_test = X_test[X_train.columns]

    before = usage_now()
    started = time.perf_counter()
    model = TabPFNClassifier(
        model_path="v4_default",
        n_estimators=spec.n_estimators,
        balance_probabilities=spec.balance_probabilities,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)
    pred = model.predict(X_test)
    seconds = time.perf_counter() - started
    after = usage_now()
    score = proba[:, positive_index(list(model.classes_))]
    return {
        "roc_auc": float(roc_auc_score(y_test, score)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "seconds": seconds,
        "actual_cost_delta": None if before is None or after is None else after - before,
        "columns_after_transform": int(X_train.shape[1]),
    }


def write_report(rows: list[dict[str, Any]], target: str) -> None:
    leaderboard = sorted(rows, key=lambda row: row["balanced_accuracy"] if row["status"] == "ok" else -1, reverse=True)
    lines = [
        "# Autofit Arena report",
        "",
        f"Target: `{target}`. Metric: held-out balanced accuracy.",
        "",
        "| rank | experiment | balanced acc. | ROC AUC | seconds | cost | idea |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(leaderboard, 1):
        cost = "n/a" if row.get("actual_cost_delta") is None else f"{row['actual_cost_delta']:.0f}"
        lines.append(
            f"| {rank} | `{row['name']}` | {row['balanced_accuracy']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['seconds']:.1f} | {cost} | {row['description']} |"
        )
    best = leaderboard[0]
    baseline = next((row for row in rows if row["name"] == "baseline"), rows[0])
    lines.extend(
        [
            "",
            f"Best: `{best['name']}` at {best['balanced_accuracy']:.4f} balanced accuracy.",
            f"Baseline: {baseline['balanced_accuracy']:.4f}; delta {best['balanced_accuracy'] - baseline['balanced_accuracy']:+.4f}.",
        ]
    )
    (RESULTS / "report.md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(8, 4.3))
    ordered = rows
    ax.plot(range(1, len(ordered) + 1), [row["balanced_accuracy"] for row in ordered], marker="o")
    ax.axhline(baseline["balanced_accuracy"], color="#6b7280", linestyle="--", label="baseline")
    ax.set_xticks(range(1, len(ordered) + 1))
    ax.set_xticklabels([row["name"] for row in ordered], rotation=30, ha="right")
    ax.set_xlabel("experiment order")
    ax.set_ylabel("held-out balanced accuracy")
    ax.set_title("Autofit Arena experiment trajectory")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "arena_trajectory.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--target", required=True)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--train-rows", type=int, default=1800)
    parser.add_argument("--test-rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--planner-url", help="Full OpenAI-compatible chat completions endpoint")
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    args = parser.parse_args()

    if not os.environ.get("TABPFN_TOKEN"):
        raise SystemExit("TABPFN_TOKEN is required")
    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
    frame = pd.read_csv(args.csv)
    if args.planner_url:
        llm = OpenAIPlanner(args.planner_url, args.model, os.getenv("ARENA_PLANNER_KEY", ""))
    elif os.getenv("HF_TOKEN"):
        llm = HuggingFaceChat(os.environ["HF_TOKEN"], model=args.model)
    else:
        llm = None
    train, _, labels, _ = split_data(frame, args.target, args.train_rows, args.test_rows, args.seed)
    planner_frame = train.copy()
    planner_frame[args.target] = labels
    rows: list[dict[str, Any]] = []
    out = RESULTS / "experiments.jsonl"
    out.write_text("")

    baseline = ExperimentSpec(
        name="baseline",
        description="native schema, default four-estimator TabPFN-4 configuration",
        transform="native",
    )
    planned = [baseline]
    for index in range(args.iterations + 1):
        if index < len(planned):
            spec = planned[index]
        else:
            leaderboard = sorted(rows, key=lambda row: row["balanced_accuracy"] if row["status"] == "ok" else -1, reverse=True)
            spec = None
            if llm is not None:
                try:
                    candidate = propose_experiment(llm, planner_frame, args.target, leaderboard, args.iterations + 1 - index)
                    if candidate.name not in {row["name"] for row in rows}:
                        spec = candidate
                except Exception as exc:  # noqa: BLE001 - the optimizer must survive weak LLM output
                    print(f"planner fallback: {exc}")
            if spec is None:
                spec = fallback_experiment(leaderboard)
        print(f"running {spec.name}: {spec.description}", flush=True)
        try:
            result = evaluate_spec(frame, args.target, spec, args.train_rows, args.test_rows, args.seed)
            row = {"status": "ok", **spec.model_dump(), **result}
        except Exception as exc:  # noqa: BLE001
            row = {"status": "failed", **spec.model_dump(), "error": repr(exc), "balanced_accuracy": None}
        rows.append(row)
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row)[:500], flush=True)

    ok_rows = [row for row in rows if row["status"] == "ok"]
    if not ok_rows:
        raise SystemExit("No valid trials. Review results/experiments.jsonl")
    write_report(ok_rows, args.target)
    print(f"wrote {RESULTS / 'report.md'}")


if __name__ == "__main__":
    main()
