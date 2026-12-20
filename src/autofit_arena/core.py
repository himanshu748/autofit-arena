from __future__ import annotations

import itertools
import json
import re
from typing import Any, Literal

import numpy as np
import pandas as pd
import requests
from pydantic import BaseModel, Field

TransformName = Literal["native", "drop_ids", "frequency", "numeric_interactions", "full_recipe"]


class ExperimentSpec(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9_]{3,40}$")
    description: str
    transform: TransformName = "native"
    n_estimators: int = Field(default=4, ge=1, le=8)
    balance_probabilities: bool = False
    max_features: int | None = Field(default=None, ge=5, le=100)


class OpenAIPlanner:
    """One explicit endpoint and credential pair per planner."""

    def __init__(self, endpoint: str, model: str, token: str = "") -> None:
        self.url = endpoint
        self.model = model
        self.token = token


    def complete(self, system: str, user: str) -> str:
        response = requests.post(
            self.url,
            headers={"Authorization": f"Bearer {self.token}"} if self.token else {},
            allow_redirects=False,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.2,
                "max_tokens": 700,
            },
            timeout=120,
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"])


class HuggingFaceChat(OpenAIPlanner):
    def __init__(self, token: str, model: str = "meta-llama/Llama-3.1-8B-Instruct") -> None:
        super().__init__("https://router.huggingface.co/v1/chat/completions", model, token)


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object found")
    return json.loads(match.group(0))


def schema_text(frame: pd.DataFrame, target: str, max_columns: int = 40) -> str:
    lines = []
    for col in frame.columns[:max_columns]:
        s = frame[col]
        examples = ", ".join(map(str, s.dropna().unique()[:3]))
        marker = " TARGET" if col == target else ""
        lines.append(f"{col}{marker}: dtype={s.dtype}, unique={s.nunique(dropna=True)}, examples=[{examples}]")
    return "\n".join(lines)


def identifier_columns(frame: pd.DataFrame) -> list[str]:
    cols = []
    for col in frame.columns:
        lowered = str(col).lower()
        unique_rate = frame[col].nunique(dropna=True) / max(1, len(frame))
        if "id" in lowered or unique_rate > 0.95:
            cols.append(str(col))
    return cols


def apply_transform(X: pd.DataFrame, transform: TransformName, *, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Learn feature choices and frequency maps only on the training partition."""
    train = X if reference is None else reference
    out = X.copy()
    if transform in {"drop_ids", "full_recipe"}:
        out = out.drop(columns=[c for c in identifier_columns(train) if c in out.columns], errors="ignore")
    if transform in {"frequency", "full_recipe"}:
        categorical = [c for c in out.columns if (pd.api.types.is_string_dtype(train[c].dtype) or train[c].dtype == object) and train[c].nunique(dropna=True) <= 100]
        for col in categorical[:8]:
            freq = train[col].value_counts(normalize=True)
            out[f"{col}__frequency"] = out[col].map(freq).astype(float).fillna(0.0)
    if transform in {"numeric_interactions", "full_recipe"}:
        numeric = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c]) and c in train and train[c].nunique(dropna=True) > 20]
        for left, right in list(itertools.pairwise(numeric))[:4]:
            denom = out[right].replace(0, np.nan)
            out[f"{left}_per_{right}"] = (out[left] / denom).replace([np.inf, -np.inf], np.nan)
    return out


def select_features(X: pd.DataFrame, y: pd.Series, max_features: int | None) -> pd.DataFrame:
    if max_features is None or X.shape[1] <= max_features:
        return X
    scores = []
    y_codes = pd.factorize(y)[0]
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_numeric_dtype(s):
            filled = s.fillna(s.median())
            score = abs(np.corrcoef(filled, y_codes)[0, 1]) if filled.std() else 0.0
        else:
            encoded = pd.factorize(s.fillna("__missing__").astype(str))[0]
            score = abs(np.corrcoef(encoded, y_codes)[0, 1]) if np.std(encoded) else 0.0
        scores.append((0.0 if np.isnan(score) else float(score), col))
    keep = [col for _, col in sorted(scores, reverse=True)[:max_features]]
    return X[keep]


def propose_experiment(
    llm: OpenAIPlanner,
    frame: pd.DataFrame,
    target: str,
    leaderboard: list[dict[str, Any]],
    remaining: int,
) -> ExperimentSpec:
    system = (
        "You are the experiment-planning component of an Autofit-style tabular optimization loop. "
        "Return exactly one compact JSON object and no prose."
    )
    user = f"""
Dataset schema:
{schema_text(frame, target)}

Metric: balanced accuracy, higher is better. Target: {target}.
Completed leaderboard, best first:
{json.dumps(leaderboard, indent=2)[:5000]}

You may propose {remaining} more experiments. Choose exactly one next experiment.
The safe action space is:
- transform: native, drop_ids, frequency, numeric_interactions, full_recipe
- n_estimators: integer 1..8
- balance_probabilities: true/false
- max_features: null or integer 5..100

Try one meaningful change at a time. Do not repeat an experiment already run. Because the target is imbalanced, consider whether probability balancing is useful before cosmetic feature changes.
JSON keys: name, description, transform, n_estimators, balance_probabilities, max_features.
""".strip()
    spec = ExperimentSpec.model_validate(extract_json(llm.complete(system, user)))
    return spec


def fallback_experiment(leaderboard: list[dict[str, Any]]) -> ExperimentSpec:
    tried = {row["name"] for row in leaderboard}
    candidates = [
        ExperimentSpec(
            name="drop_ids",
            description="remove identifier-like columns that cannot generalize",
            transform="drop_ids",
        ),
        ExperimentSpec(
            name="frequency",
            description="add categorical frequency signals",
            transform="frequency",
        ),
        ExperimentSpec(
            name="balanced_native",
            description="balance class probabilities on the native table",
            transform="native",
            balance_probabilities=True,
        ),
        ExperimentSpec(
            name="full_recipe",
            description="combine identifier removal, frequencies, and numeric ratios",
            transform="full_recipe",
        ),
        ExperimentSpec(
            name="wide_ensemble",
            description="use a larger ensemble on the cleaned recipe",
            transform="full_recipe",
            n_estimators=8,
        ),
    ]
    for candidate in candidates:
        if candidate.name not in tried:
            return candidate
    index = len(tried) + 1
    return ExperimentSpec(
        name=f"feature_select_{index}",
        description="compact feature-selected variant",
        transform="full_recipe",
        max_features=30,
    )
