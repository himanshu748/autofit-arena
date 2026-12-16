"""Render docs/dashboard.html from recorded results. Makes no TabPFN or LLM calls."""

from __future__ import annotations

import argparse
from pathlib import Path

from autofit_arena.dashboard import build_html, load_experiments

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default=str(ROOT / "results" / "experiments.jsonl"))
    parser.add_argument("--report", default=str(ROOT / "results" / "report.md"))
    parser.add_argument("--kaggle", default=str(ROOT / "results" / "kaggle_lightgbm_metrics.csv"))
    parser.add_argument("--out", default=str(ROOT / "docs" / "dashboard.html"))
    args = parser.parse_args()
    rows = load_experiments(Path(args.experiments))
    page = build_html(rows, Path(args.report).read_text(), Path(args.kaggle))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(f"wrote {out} ({len(rows)} experiments)")


if __name__ == "__main__":
    main()
