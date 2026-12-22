# Autofit Arena

**[Rank trials by accuracy, balanced accuracy or AUC](https://himanshu748.github.io/tabpfn-workshop/arena/#lab)** · Interactive replay using recorded results. No API key required.

[![CI](https://github.com/himanshu748/autofit-arena/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu748/autofit-arena/actions/workflows/ci.yml)

Advent of TabPFN-4, Door 3 (Impress the Grandmaster).

An open model (`openai/gpt-oss-120b`) planned TabPFN-4 experiments through Hugging Face Router. Five successful configurations used 122,060 measured tokens in total. The log also retains a failed request. This Python implementation reproduces the iterative Autofit workflow through an OpenAI-compatible endpoint.

**Video:** [Autofit Arena — provider-portable TabPFN optimization](https://youtu.be/y3kgGl2RKsg)

**Track B · Porting the planner.** The TabPFN evidence is the [IBM Telco session](results/report.md) and its [trial log](results/experiments.jsonl). The Kaggle section below documents separate baseline work. Its public notebook scores must not be attributed to TabPFN or the planner.

I told the planner to optimize balanced accuracy and consider class balancing because about a quarter of customers churned. It proposed enabling probability balancing. Against the baseline, that caught 47 more churners at a cost of 76 more false calls on 600 validation rows. The ROC AUC was unchanged. The prompt supplied a hypothesis, and the session tested it alongside competing changes.

## Replay the session without API keys

Use Python 3.12 with the lightweight dependencies below. The registry reads a completed session and exports one validated configuration for a fresh retest. The planner and TabPFN service are only needed to generate new trials.

```sh
python -m pip install pandas numpy pydantic requests
PYTHONPATH=src python -m autofit_arena.registry results/experiments.jsonl
PYTHONPATH=src python -m autofit_arena.registry results/experiments.jsonl --metric roc_auc
PYTHONPATH=src python -m autofit_arena.registry results/experiments.jsonl --metric accuracy
```

| Objective | Action within eight seconds | Why |
|---|---|---|
| Balanced accuracy | Retest balancing | +0.06163 on the validation set |
| ROC AUC | Retest numeric interactions with balancing | +0.00036, a small exploratory lead |
| Accuracy | Hold | No successful alternative improved on baseline |

[Default JSON export](results/retest.json) · [Source](src/autofit_arena/registry.py) · [Tests](tests/test_registry.py)

A hold returns exit status 1 so a pipeline can stop. A retest returns 0 with a configuration compatible with `ExperimentSpec`, plus rejection reasons for each excluded trial. Use `--minimum-gain` to reject small changes. A candidate also has to retain ROC AUC within 0.001 of baseline. The export contains settings only. No model is deployed, and the same validation rows cannot confirm the selected gain.

## Does the threshold tradeoff survive outside the search?

[Reproduce the CPU check](scripts/confirm_threshold.py) · [Inspect the numbers](results/threshold_transfer.json)

I excluded the 1,800 training and 600 validation rows from the original seed-0 split. On the other **4,643 customers**, a local TabPFN v1 model trained on 900 of the original training rows produced these results.

| Decision threshold | Balanced accuracy | Accuracy | Missed churners | False alarms |
|---|---:|---:|---:|---:|
| 0.5 | 69.93% | 79.13% | 612 | 357 |
| Training churn rate (0.2656) | 75.39% | 75.88% | 316 | 804 |

The lower threshold caught 296 more churners and added 447 false alarms. It pays off under a simple loss model when a miss costs more than 447 / 296 ≈ 1.51 false alarms. ROC AUC stays at 0.8323 because the scores are identical. A paired, class-stratified bootstrap with 5,000 draws gives a 95% interval of **+4.14 to +6.78 percentage points** for the balanced accuracy change, conditional on this fitted model and split.

This tests a threshold mechanism on a different model. The original TabPFN-4 gain still needs independent replication. The historical frequency trial computed counts before splitting. The current runner learns frequency maps, feature choices and numeric conversions from training rows alone and gives the planner only training examples. The native baseline and balancing trial did not use frequency features.

Run the check in a separate Python 3.12 environment after fetching the CSV. The legacy package downloads model weights on first use.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install scikit-learn==1.6.1 pandas requests
python -m pip install --no-deps tabpfn==0.1.11
OMP_NUM_THREADS=3 python scripts/confirm_threshold.py
```

## What it does

Autofit Arena treats tabular optimization as a constrained experiment loop:

1. summarize the CSV schema for the LLM planner;
2. ask for one bounded, machine-checkable experiment as JSON;
3. validate it with Pydantic;
4. execute it with TabPFN-4;
5. put the held-out result back on the leaderboard;
6. repeat with that evidence in context.

The planner is intentionally not free to execute code. Its action space is limited to safe knobs:

- schema cleanup (`drop_ids`)
- categorical frequency features
- numeric interaction/ratio features
- compact feature selection
- TabPFN ensemble size
- class-probability balancing

If the LLM returns invalid JSON, repeats itself, or proposes an invalid setting, the runner falls back to a deterministic experiment list. That makes the loop resilient enough to use with smaller open models.

## Demo result: Telco churn

Dataset: IBM Telco customer churn. Same split, seed, and evaluation budget for each experiment. Primary metric: held-out balanced accuracy.

| rank | experiment | balanced acc. | ROC AUC | seconds | idea |
|---:|---|---:|---:|---:|---|
| 1 | `balance_probs` | **0.7870** | 0.8651 | 4.8 | Enable probability balancing for class imbalance |
| 2 | `numeric_interactions_balanced` | 0.7841 | 0.8655 | 4.9 | Numeric interactions + balancing |
| 3 | `frequency_balanced` | 0.7830 | 0.8642 | 4.9 | Frequency features + balancing |
| 4 | `drop_ids_balanced` | 0.7775 | 0.8643 | 14.5 | Drop identifier + balancing |
| 5 | `baseline` | 0.7253 | 0.8651 | 6.5 | Native schema, default TabPFN-4 configuration |

![Experiment trajectory](docs/assets/arena_trajectory.png)

The important part is not that feature engineering magically improved the model. ROC AUC barely moved. The planner instead found the class-balance failure mode: switching on probability balancing improved balanced accuracy from **0.7253 to 0.7870** (**+0.0616**).

### Is the gain real, and is it TabPFN's?

Two honest caveats and one check:

- **Selection on the same split.** All five experiments were scored on the same 600 held-out rows and the best was picked from them, so the +0.0616 is an optimistic estimate of what the winner would score on fresh rows.
- **The gain is in the decisions.** ROC AUC stayed between 0.864 and 0.866 for every TabPFN-4 experiment; mostly the decision threshold moved. Balancing helps because about 26% of customers churn.
- **The mechanism holds for another model.** `scripts/mechanism_check.py` (no TabPFN calls) trains LightGBM with and without class balancing on the same 1,800 / 600 split procedure over five seeds. Balancing raised balanced accuracy on every seed, by 0.029 on average (0.7058 to 0.7352), and left ROC AUC unchanged (0.8234 vs 0.8245). Results are in `results/mechanism_check.csv`.

The same check puts TabPFN-4's ranking quality in context: on seed 0, LightGBM reaches 0.809 ROC AUC from 1,800 rows, while TabPFN-4 reaches 0.865 on the same seed and split procedure. The planner's choice improved how TabPFN-4 thresholds; TabPFN-4 was already the better ranker.

A multi-seed TabPFN-4 repeat would need additional API usage. The original baseline and balancing trials each used 24,515 tokens.

One generated experiment was rejected during development because it requested `n_estimators=12`; the TabPFN server allows at most 8. The schema now enforces that limit before spending tokens.

## Kaggle companion baseline for Playground S6E12

`scripts/kaggle_lightgbm.py` trains a local LightGBM baseline on the current Kaggle Playground attrition data as a scale/cost comparison. On a stratified holdout it reached **0.832822 ROC AUC** across **699,689 training rows**. The submitted file scored **0.83241 public ROC AUC** on Kaggle (`submission ref 59930782`). It writes a valid `results/kaggle_lightgbm_submission.csv`; no TabPFN tokens are needed for that baseline.

For leaderboard context, I also submitted two clearly labeled public-notebook reproductions: Naji's shared OOF blend scored **0.83890** (`59930867`), and the 265-member GenTF bag shared by `goodpjw2008` scored **0.83906** (`59930896`). Those are not presented as original model training; they are reference points for how far the local baseline is from the current public frontier.

This is deliberately separate from the Arena result: the Arena demonstrates small-data experiment planning with TabPFN, while the Kaggle baseline shows what a strong local booster does when hundreds of thousands of rows are available.

## Why another provider?

The original Autofit workflow is centered on Claude Code. This repo keeps the useful part — iterative experiment selection with evidence — but swaps the planner transport for a standard OpenAI-compatible chat endpoint. The default model is `openai/gpt-oss-120b` through Hugging Face Router.

That makes the pattern easier to reuse in places where a coding-agent subscription is unavailable, where an organization standardizes on a different model provider, or where the planner needs to run as a small batch component rather than inside an interactive coding agent.

Upstream discussion: [PriorLabs/autofit#37 — Make the agent backend provider-pluggable](https://github.com/PriorLabs/autofit/issues/37).

Prior Labs replied on Dec 16: "we will definitely look into the best way forward. But in the end the internal autofit agent also needs a coding harness. But will keep you posted!" That is a fair limit on this port. Autofit's agent can write arbitrary code inside a coding harness, while this planner only chooses from the fixed `ExperimentSpec` action space. The narrower space is what makes it cheap to validate and run from a plain chat endpoint, but it cannot invent a transformation that the schema does not already allow. No later reply had come in by Dec 22.

## Quickstart

```bash
uv sync
uv run python scripts/fetch_demo_data.py

export TABPFN_TOKEN=...
export HF_TOKEN=...

uv run python scripts/run_arena.py data/telco_churn.csv \
  --target Churn \
  --iterations 5 \
  --model openai/gpt-oss-120b
```

For a different OpenAI-compatible server, pass the full chat endpoint and model name. The custom endpoint uses only `ARENA_PLANNER_KEY` if set. A local server can run without a planner key. TabPFN-4 evaluation still requires service access. The planner receives training schema examples and trial feedback, so use a trusted provider.

```sh
uv run python scripts/run_arena.py data/telco_churn.csv --target Churn \
  --planner-url http://localhost:8080/v1/chat/completions --model local --iterations 3
```

Outputs:

- `results/experiments.jsonl` — every attempted experiment, including failures
- `results/report.md` — ranked report
- `docs/assets/arena_trajectory.png` — experiment trajectory plot
- `docs/dashboard.html` — static dashboard, rebuilt from the two files above with `scripts/build_dashboard.py`

Results dashboard (no TabPFN or LLM calls, no tokens needed):

```bash
uv run python scripts/build_dashboard.py   # writes docs/dashboard.html
```

The page shows the summary numbers, the run-order trajectory with the running best, every experiment including the rejected `n_estimators=12` run, the measured usage deltas, the Kaggle LightGBM holdout with its provenance note, and the raw `results/report.md`. Open `docs/dashboard.html` in a browser.

For the mechanism check (local LightGBM, no tokens):

```bash
uv run python scripts/mechanism_check.py   # writes results/mechanism_check.csv
```

For the Kaggle baseline:

```bash
# Put train.csv and test.csv in /home/ubuntu/kaggle/s6e12 or edit DATA in the script.
uv run python scripts/kaggle_lightgbm.py
```

## Design notes

- **Structured action space:** `ExperimentSpec` is validated before execution.
- **Planner/provider isolation:** `HuggingFaceChat` is a small client; use `--planner-url` and `--model` to switch providers without editing code.
- **Failure visibility:** failed experiments are kept in `experiments.jsonl` rather than hidden.
- **Metric honesty:** balanced accuracy is the primary demo metric because the target is imbalanced; ROC AUC is retained as a ranking-quality check.
- **Budget awareness:** measured service cost is recorded per experiment where available.

## Limitations

- The demo uses one dataset and one seed; it is evidence for the loop, not a broad AutoML benchmark.
- The feature transformations are intentionally small and conservative. This is not a full feature-engineering search engine.
- Small open models sometimes produce malformed JSON or duplicate experiment names. The validator and fallback handle that, but a stronger planner model should propose better experiments.
- The Kaggle LightGBM baseline is a comparator, not a claim that boosted trees replace TabPFN.

## Development

```bash
uv run pytest -q
uv run ruff check .
```
