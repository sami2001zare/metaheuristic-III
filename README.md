# metaheuristic-III — Phase 1: three-class (−1 / 0 / 1) classification

An end-to-end solution for the *Evolutionary Algorithms* course project (phase 1):
causal feature engineering for a triple-barrier labelling problem, purged time-series
validation, a benchmark matrix of tabular models, an **NSGA-II** search over feature
families and hyper-parameters (with a matched random-search control), and a
submission-ready **Model Package** that obeys the guide's interface.

```
.
├── package_template/        the deliverable package (single source of truth for features)
│   ├── model.py             class Model: __init__(artifacts_dir) / reset(seed) / update(window, now)
│   └── artifacts/           filled in by training/finalize.py
├── training/
│   ├── data.py              data loading + cached causal feature matrix
│   ├── core.py              model zoo, fitted preprocessing, decision-rule (offset) tuning
│   ├── experiments.py       baselines, zoo, feature ablation, imbalance handling
│   ├── ea.py                NSGA-II, evaluator, random-search control
│   ├── optimize.py          runs the search, writes reports/ea_run.json + convergence plot
│   └── finalize.py          fits the champion, writes/zip the package, hold-out replay
├── ea_sdk/                  metrics (hard-label OVR AUC, Macro-F1, MCC), purged splits, replay
├── tools/                   synthetic data generator + report assembler
├── tests/                   contract tests (interface, causality, determinism, robustness)
├── docs/                    SETUP (how to run), METHODS (design + results), MODEL_CARD
└── examples/constant/       the guide's "always 0" example package, runnable
```

## Quick start

```bash
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas scikit-learn scipy joblib matplotlib

# data: drop the course file at data/train_benchmark_1.csv, or generate a stand-in
python tools/make_synthetic_data.py --out data/train_benchmark_1.csv --rows 60000

python training/experiments.py baselines   # constant / logistic baselines
python training/experiments.py models      # logit / RF / ExtraTrees / HistGB
python training/experiments.py ablation    # feature families
python training/experiments.py imbalance   # class weights + tuned offsets
python training/optimize.py                # NSGA-II search + random-search control
python training/select.py                  # full-strength re-score of the survivors
python tools/audit.py                      # metric identity, split purging, label span
python tools/leakage_check.py              # leakage self-check (past-only vs future path)
python training/ablation_review.py         # A/B: calibration, thresholds, weights, regimes
python training/evaluate.py                # paired stats over 8 purged blocks (CIs, Holm)
python training/tune_hgb.py                # decoupled HGB hyper-parameter grid
python training/finalize.py                # build package + hold-out replay
python tools/report.py                     # reports/final_report.md
python tests/test_model_package.py         # contract tests
python ea_sdk/replay.py --package submission/package --data data/train_benchmark_1.csv
```

## The package contract (what gets graded)

* `manifest.json`, `model.py`, `artifacts/`, `requirements.txt` at the ZIP root.
* `update(window, now)` returns a **Python `int`** in {−1, 0, 1}, once per row, in time
  order, with `window` ≤ 288 rows and no access to anything before the current evaluation
  block; the first 288 rows are warm-up (valid output required, not scored).
* No lookahead: every feature uses ≤ 250 trailing rows and is computed by the same
  function offline and online. No label-derived features anywhere.
* Deterministic: `reset(seed)` seeds the RNGs, inference is a pure function of `window`.
* CPU only, ≤ 200 MB, no network, no dependency beyond the pre-installed
  numpy/pandas/scikit-learn/scipy/joblib stack.

## Key design choices

| decision | reason |
|---|---|
| One-vs-rest AUC on **hard labels** = balanced accuracy per class | the score cannot be tuned by ranking, only by the operating point → class offsets are fitted on validation data under the official metric |
| Purged walk-forward with a 600-row gap; final 20 % untouched | triple-barrier labels overlap in time; a shuffled or naive split leaks |
| Sklearn-only model zoo (logit, RF, ExtraTrees, HistGradientBoosting) | xgboost/lightgbm would be downloaded at build time, add size; HistGB is the same algorithm family (histogram GBDT) |
| NSGA-II with a 2-objective genome (score, feature count) | the project asks for evolutionary search; the Pareto front exposes the accuracy/complexity trade-off |
| Random search with an identical budget | answers "did evolution help?" empirically |
| Deep/sequence models rejected | 2 CPU cores, 20-minute row-by-row budget, tabular features |
| Champions persisted by **column name**, not by GA bitmask | feature-library changes reorder a positional mask (real bug found in review) |
| Calibration / per-class thresholds / sample weights measured, not adopted | none beat the offset rule beyond fold noise (see `docs/REVIEW_ROUND2.md`) |
| 104 features = GA champion + volatility/regime families | only change to survive 8-block paired testing (Δ +0.0104, Holm p=0.009, 8/8 blocks) |

## Results

See [`docs/METHODS.md`](docs/METHODS.md) and the generated
[`reports/final_report.md`](reports/final_report.md) for the full tables (baselines, zoo,
ablation, imbalance handling, EA vs random search, hold-out confusion matrix, runtime).

> The course training file is **not** included in this repository. All numbers reported
> here were produced on a synthetic stand-in with the same contract
> (`tools/make_synthetic_data.py`); they validate the pipeline, not leaderboard accuracy.
> Re-run `training/optimize.py` and `training/finalize.py` with the real CSV to get the
> real numbers.

## Roadmap: the first thing to do on real data

Ranked by expected effect, not by effort. Items 1–2 are prerequisites for trusting anything
else; items 3+ are experiments that must be pre-registered and scored on the hold-out once.

1. **Validate the file, then re-fit everything on it.** Nothing in this repository is evidence
   about the market until this happens.
   ```bash
   python training/schema_check.py --expected-features submission/package/artifacts/features.json
   python training/evaluate.py --blocks 8 --stride 3 --variants champion,all_features --out reports/real_eval.json
   python training/finalize.py            # rebuilds submission/model_package.zip
   ```
   `schema_check` blocks on contract violations (labels outside {−1,0,1}, non-monotone time,
   duplicate rows, missing inputs) and warns on the things that silently hurt (calendar gaps,
   class-mix drift, structural missingness).
2. **Report both AUCs and PBO from now on.** `training/metrics_ext.py` gives the
   threshold-free probability AUC next to the leaderboard's hard-label AUC (on the synthetic
   hold-out they differ by 0.13 — the model ranks better than its single operating point), and
   CSCV PBO per comparison family. `docs/ROUND5.md` §2 explains why re-thresholding cannot
   improve all four reported numbers at once.
3. **Gap-aware features.** Row-based lags/z-scores splice across exchange gaps; the synthetic
   file alone has 624 of them. Reset or NaN-mask at multi-bar gaps, then impute. Testable with
   the data already in hand.
4. **New information, one source at a time.** Cross-sectional ranks across symbols, then deeper
   microstructure (cancel-to-trade, queue imbalance beyond levels 1/2/5, sweep pressure).
   Pre-register the mechanism, add one source, score the untouched hold-out once.
5. **Regime-conditional reporting.** `training/regime_report.py` slices the hold-out by
   volatility, trend and session; a model that is flat overall but strong in one regime is a
   different product. Up-trends are already 7.6 points worse than down-trends on the stand-in.

**Not on the roadmap, because it was measured and failed:** more ensemble members (block win did
not transfer, `docs/ROUND4.md`), stacking (worse than equal weights), more GA generations on the
same rows, and de-novo threshold tuning (`docs/ROUND5.md` §2).

## Docs

* [`docs/SETUP.md`](docs/SETUP.md) — environment, data, exact reproduction commands, determinism, cost table
* [`docs/METHODS.md`](docs/METHODS.md) — metric analysis, validation design, features, model matrix, EA design, results
* [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — what is shipped, how it was selected, limitations
* [`docs/REFLECTION.md`](docs/REFLECTION.md) — what worked, what did not, next steps
* [`docs/AUDIT.md`](docs/AUDIT.md) — metric / splitter / label-span audit (task 1)
* [`docs/REVIEW_ROUND2.md`](docs/REVIEW_ROUND2.md) — every review proposal, measured
* [`docs/STATISTICS.md`](docs/STATISTICS.md) — the paired-block evaluation protocol
* [`docs/ROUND3.md`](docs/ROUND3.md) — statistical round: what survived, what did not
* [`docs/ROUND4.md`](docs/ROUND4.md) — ensembles: block win, hold-out rejection, and why
* [`docs/ROUND5.md`](docs/ROUND5.md) — metric-aligned rules, nested selection, PBO, real-data gates
* [`reports/final_report.md`](reports/final_report.md) — generated tables for every experiment
