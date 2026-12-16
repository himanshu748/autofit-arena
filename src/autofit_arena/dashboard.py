"""Static HTML dashboard for recorded Arena results.

Reads only files already in ``results/``; it never calls TabPFN or an LLM, so it
costs no tokens and can be rebuilt in CI or on a laptop without credentials.
"""

from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
from typing import Any


def load_experiments(path: Path) -> list[dict[str, Any]]:
    """Load every experiment record, keeping failures and file order (= run order)."""
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _fmt(value: Any, digits: int = 4) -> str:
    number = _num(value)
    return "&ndash;" if number is None else f"{number:.{digits}f}"


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok" and _num(r.get("balanced_accuracy")) is not None]
    baseline = next((r for r in ok if r.get("name") == "baseline"), None)
    best = max(ok, key=lambda r: r["balanced_accuracy"], default=None)
    costs = [_num(r.get("actual_cost_delta")) for r in rows]
    return {
        "runs": len(rows),
        "ok": len(ok),
        "failed": len(rows) - len(ok),
        "baseline": baseline,
        "best": best,
        "delta": None
        if baseline is None or best is None
        else best["balanced_accuracy"] - baseline["balanced_accuracy"],
        "measured_cost": sum(c for c in costs if c is not None),
    }


def _trajectory_svg(rows: list[dict[str, Any]], width: int = 640, height: int = 240) -> str:
    """Balanced accuracy per run in run order, with the running best as a step line."""
    pad_l, pad_r, pad_t, pad_b = 52, 16, 16, 40
    values = [_num(r.get("balanced_accuracy")) for r in rows]
    finite = [v for v in values if v is not None]
    if not finite:
        return "<p>No successful runs to plot.</p>"
    lo = math.floor(min(finite) * 100) / 100 - 0.01
    hi = math.ceil(max(finite) * 100) / 100 + 0.01
    n = len(rows)

    def x(i: int) -> float:
        return pad_l + (width - pad_l - pad_r) * (i / max(1, n - 1))

    def y(v: float) -> float:
        return pad_t + (height - pad_t - pad_b) * (1 - (v - lo) / (hi - lo))

    label = "Balanced accuracy by experiment, in run order"
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{label}">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        parts.append(
            f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
            f'<text x="{pad_l - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v:.2f}</text>'
        )
    best_so_far: float | None = None
    step = []
    for i, v in enumerate(values):
        if v is not None:
            best_so_far = v if best_so_far is None else max(best_so_far, v)
        if best_so_far is not None:
            step.append(f"{x(i):.1f},{y(best_so_far):.1f}")
    if step:
        parts.append(f'<polyline points="{" ".join(step)}" class="best"/>')
    for i, (row, v) in enumerate(zip(rows, values, strict=True)):
        name = html.escape(str(row.get("name", f"run {i + 1}")))
        if v is None:
            parts.append(
                f'<text x="{x(i):.1f}" y="{height - pad_b + 2:.1f}" class="fail" '
                f'text-anchor="middle">&#x2715;<title>{name}: failed</title></text>'
            )
        else:
            parts.append(
                f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="5" class="pt">'
                f"<title>{name}: {v:.4f}</title></circle>"
            )
        parts.append(
            f'<text x="{x(i):.1f}" y="{height - 8}" class="tick" text-anchor="middle">{i + 1}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _kaggle_section(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return ""
    r = rows[0]
    return f"""
<section>
  <h2>Kaggle companion baseline (separate from the Arena)</h2>
  <p>Local LightGBM trained in this repo by <code>scripts/kaggle_lightgbm.py</code>.
  Holdout ROC AUC <b>{_fmt(r.get("validation_auc"))}</b> on
  {int(float(r.get("rows", 0))):,} training rows (best iteration {html.escape(str(r.get("best_iteration", "")))}).</p>
  <p class="note">Provenance: only this LightGBM baseline is original training. The public-notebook
  leaderboard submissions mentioned in the README are labeled reproductions of other people's shared
  work, kept as reference points; they are not shown here as results of this project.</p>
</section>"""


def build_html(
    rows: list[dict[str, Any]],
    report_md: str,
    kaggle_metrics: Path | None = None,
    title: str = "Autofit Arena results",
) -> str:
    s = summarize(rows)
    table = []
    for i, r in enumerate(rows, start=1):
        status = html.escape(str(r.get("status", "")))
        detail = html.escape(str(r.get("error", r.get("description", ""))))
        table.append(
            f'<tr class="{status}"><td>{i}</td><td><code>{html.escape(str(r.get("name", "")))}</code></td>'
            f"<td>{status}</td><td>{html.escape(str(r.get('transform', '')))}</td>"
            f"<td>{html.escape(str(r.get('n_estimators', '')))}</td>"
            f"<td>{'yes' if r.get('balance_probabilities') else 'no'}</td>"
            f"<td>{_fmt(r.get('balanced_accuracy'))}</td><td>{_fmt(r.get('roc_auc'))}</td>"
            f"<td>{_fmt(r.get('seconds'), 1)}</td><td>{_fmt(r.get('actual_cost_delta'), 0)}</td>"
            f"<td class=\"detail\">{detail}</td></tr>"
        )
    best = s["best"]
    base = s["baseline"]
    cards = [
        ("Experiments", f"{s['runs']} ({s['failed']} failed)"),
        ("Baseline bal. acc.", _fmt(base["balanced_accuracy"]) if base else "&ndash;"),
        (
            "Best bal. acc.",
            f"{_fmt(best['balanced_accuracy'])} <small><code>{html.escape(best['name'])}</code></small>"
            if best
            else "&ndash;",
        ),
        ("Gain vs baseline", "&ndash;" if s["delta"] is None else f"{s['delta']:+.4f}"),
        ("Measured usage (sum of deltas)", f"{s['measured_cost']:,.0f} tokens"),
    ]
    card_html = "".join(f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in cards)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --fg:#111827; --muted:#6b7280; --line:#e5e7eb; --accent:#2563eb; --bad:#b91c1c; --bg:#fff; --panel:#f9fafb; }}
@media (prefers-color-scheme: dark) {{ :root {{ --fg:#e5e7eb; --muted:#9ca3af; --line:#374151; --accent:#60a5fa; --bad:#f87171; --bg:#111827; --panel:#1f2937; }} }}
body {{ font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); max-width: 1100px; margin: 2rem auto; padding: 0 1rem; }}
h1 {{ margin-bottom: .2rem; }} .sub {{ color: var(--muted); margin-top: 0; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .75rem; margin: 1.5rem 0; }}
.card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: .7rem .9rem; }}
.k {{ color: var(--muted); font-size: .8rem; }} .v {{ font-size: 1.25rem; font-weight: 600; }}
table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
th, td {{ border-bottom: 1px solid var(--line); padding: .4rem .5rem; text-align: left; vertical-align: top; }}
td:nth-child(n+5):not(.detail) {{ text-align: right; font-variant-numeric: tabular-nums; }}
tr.failed td {{ color: var(--bad); }} .detail {{ color: var(--muted); max-width: 320px; word-break: break-word; }}
svg {{ width: 100%; max-width: 680px; }} .grid {{ stroke: var(--line); }}
.tick {{ fill: var(--muted); font-size: 11px; }} .pt {{ fill: var(--accent); }}
.best {{ fill: none; stroke: var(--accent); stroke-dasharray: 4 3; opacity: .6; }} .fail {{ fill: var(--bad); font-size: 14px; }}
pre {{ background: var(--panel); border: 1px solid var(--line); padding: 1rem; overflow-x: auto; font-size: .82rem; }}
.note {{ color: var(--muted); font-size: .88rem; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p class="sub">Built from <code>results/experiments.jsonl</code> and <code>results/report.md</code>. No new TabPFN or LLM calls were made to render this page.</p>
<div class="cards">{card_html}</div>
<section>
  <h2>Trajectory</h2>
  <p class="note">Each dot is one experiment in run order; the dashed line is the best balanced accuracy so far. &#x2715; marks a failed run.</p>
  {_trajectory_svg(rows)}
</section>
<section>
  <h2>All experiments, including failures</h2>
  <table>
    <thead><tr><th>#</th><th>experiment</th><th>status</th><th>transform</th><th>estimators</th><th>balanced probs</th><th>bal. acc.</th><th>ROC AUC</th><th>seconds</th><th>usage delta</th><th>idea / error</th></tr></thead>
    <tbody>{"".join(table)}</tbody>
  </table>
  <p class="note">Usage delta is the change in the account's TabPFN usage reading around each run. It is measured, not estimated, but other jobs on the same account can fall inside that window.</p>
</section>
{_kaggle_section(kaggle_metrics)}
<section>
  <h2>Generated report</h2>
  <pre>{html.escape(report_md)}</pre>
</section>
</body>
</html>
"""
