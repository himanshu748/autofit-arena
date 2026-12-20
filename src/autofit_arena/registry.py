"""Export a replayable candidate configuration from an Arena session."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .core import ExperimentSpec

METRICS = ("balanced_accuracy", "accuracy", "roc_auc")


def select(records, metric="balanced_accuracy", seconds=8.0, minimum_gain=0.0):
    """Require a baseline improvement and bound trading away ranking quality."""
    if metric not in METRICS or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Choose an available metric and a positive time budget")
    if not math.isfinite(minimum_gain) or minimum_gain < 0:
        raise ValueError("Use a finite, nonnegative improvement")
    if len({r["name"] for r in records}) != len(records):
        raise ValueError("Run names must be unique within one session")
    baselines = [r for r in records if r["name"] == "baseline" and r["status"] == "ok"]
    if len(baselines) != 1:
        raise ValueError("Exactly one successful baseline required")
    baseline = baselines[0]
    for row in records:
        if row["status"] != "ok":
            continue
        for k in (*METRICS, "seconds"):
            x = row.get(k)
            if (
                type(x) not in (float, int)
                or not math.isfinite(x)
                or x < 0
                or (k != "seconds" and x > 1)
            ):
                raise ValueError(f"Invalid {k} in {row['name']}")
    eligible = []
    audit = []
    for row in records:
        if row is baseline:
            continue
        reasons = []
        if row["status"] != "ok":
            reasons.append("failed run")
        else:
            spec = ExperimentSpec.model_validate(row)
            lift = row[metric] - baseline[metric]
            if lift <= 0 or lift < minimum_gain:
                reasons.append("insufficient improvement")
            if row["roc_auc"] < baseline["roc_auc"] - 0.001:
                reasons.append("ranking regression")
            if row["seconds"] > seconds:
                reasons.append("time limit")
            if not reasons:
                eligible.append((row, spec))
        audit.append({"name": row["name"], "reasons": reasons})
    result = {
        "objective": metric,
        "max_seconds": seconds,
        "minimum_gain": minimum_gain,
        "baseline": baseline[metric],
        "decision": "hold",
        "audit": audit,
    }
    if eligible:
        winner, spec = min(
            eligible, key=lambda pair: (-pair[0][metric], pair[0]["seconds"], pair[0]["name"])
        )
        result.update(
            decision="retest",
            configuration=spec.model_dump(),
            validation_score=winner[metric],
            gain=winner[metric] - baseline[metric],
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("--metric", choices=METRICS, default=METRICS[0])
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--minimum-gain", type=float, default=0)
    args = p.parse_args()
    # Some early failed runs have a nonstandard NaN placeholder. Successful rows must be finite.
    records = [
        json.loads(line, parse_constant=lambda _: None)
        for line in args.session.read_text().splitlines()
        if line.strip()
    ]
    result = select(records, args.metric, args.seconds, args.minimum_gain)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["decision"] == "retest" else 1


if __name__ == "__main__":
    raise SystemExit(main())
