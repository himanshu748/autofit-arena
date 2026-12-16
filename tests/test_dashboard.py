from pathlib import Path

from autofit_arena.dashboard import build_html, load_experiments, summarize

ROOT = Path(__file__).resolve().parents[1]


def test_summary_matches_recorded_results():
    rows = load_experiments(ROOT / "results" / "experiments.jsonl")
    s = summarize(rows)
    assert s["failed"] >= 1  # the rejected n_estimators=12 run is kept
    assert s["best"]["name"] == "balance_probs"
    assert round(s["delta"], 4) == 0.0616


def test_html_keeps_failures_and_escapes_text(tmp_path):
    rows = [
        {"status": "ok", "name": "baseline", "balanced_accuracy": 0.7, "roc_auc": 0.8},
        {"status": "failed", "name": "bad<script>", "error": "HTTP 422 <le 8>", "balanced_accuracy": float("nan")},
    ]
    page = build_html(rows, "# report <b>", kaggle_metrics=tmp_path / "missing.csv")
    assert "bad&lt;script&gt;" in page
    assert "<script>" not in page
    assert "HTTP 422 &lt;le 8&gt;" in page
    assert "Kaggle companion" not in page  # absent metrics file is skipped, not invented
