# Setup, data and reproducibility

## 1. Environment

Grading environment (per the guide): Python 3.12 with these libraries **pre-installed**
and no others:

```
numpy==2.5.4      pandas==2.2.3     scikit-learn==1.9.1   scipy==1.18.1
joblib==1.6.0     threadpoolctl==3.8.0   python-dateutil==4.0.0
pytz==2026.6      tzdata==2026.6
```

Anything else (xgboost, lightgbm, matplotlib, pytest) would have to be downloaded during
package build and counts against the 200 MB / 30-minute limits, so **the shipped package
uses numpy + pandas + scikit-learn + joblib only**.

For local development:

```bash
python3.12 -m venv .venv
.venv/bin/pip install numpy pandas scikit-learn scipy joblib matplotlib pytest
```

## 2. Data

The training file (`data/train_benchmark_1.csv`) ships with the course materials and is
**not** part of this repository (`.gitignore` excludes `data/*.csv`). Put it at
`data/train_benchmark_1.csv`.

If the file is absent, every script above still runs on a *synthetic stand-in* with the
same contract (ordered rows, `time` + `label`, missing values, triple-barrier labels in
{-1,0,1}, unlabelled tail):

```bash
python tools/make_synthetic_data.py --out data/train_benchmark_1.csv --rows 60000
```

Results obtained on synthetic data only prove that the pipeline works; they say nothing
about leaderboard performance. Re-run everything on the real file when available.

## 3. Reproduce everything

Full run takes ~2.5 h on 2 vCPU (dominated by the EA and its random-search control).

```bash
# 1. dataset (skip when the real file is present)
python tools/make_synthetic_data.py --out data/train_benchmark_1.csv --rows 60000

# 2. benchmarks (baselines -> zoo -> feature ablation -> imbalance handling)
python training/experiments.py baselines --data data/train_benchmark_1.csv
python training/experiments.py models    --data data/train_benchmark_1.csv
python training/experiments.py ablation  --data data/train_benchmark_1.csv
python training/experiments.py imbalance --data data/train_benchmark_1.csv

# 3. evolutionary search (NSGA-II over feature families + hyper-parameters)
python training/optimize.py --data data/train_benchmark_1.csv --pop 14 --gens 8 --seed 0

# 4. re-score the survivors at full strength (still inside the search region)
python training/select.py --data data/train_benchmark_1.csv

# 5. build the package and evaluate it once on the untouched hold-out tail
python training/finalize.py --data data/train_benchmark_1.csv

# 6. audits and the review-proposal A/B experiments
python tools/audit.py                     # metrics, splitter purging, label-span estimate
python tools/leakage_check.py             # past-only feature vs future-path check
python tools/weights.py                   # Lopez de Prado sample-weight diagnostics
python training/ablation_review.py        # calibration / thresholds / weights / regimes
python training/ablation_review.py --split cpcv --groups 4 --only reference,threshold_decision \
    --max-folds 6                          # confirmation on combinatorial purged CV

# 6b. statistical evaluation (paired blocks, CIs, Holm) and decoupled HGB tuning
python training/evaluate.py --blocks 8 --stride 3
python training/evaluate.py --blocks 8 --stride 1 --variants champion,with_new_families,with_new_tuned \
    --out reports/evaluation_confirm.json     # confirmation at full resolution
python training/tune_hgb.py --blocks 8 --stride 2 --columns with_new

# 7. assemble the markdown report from the JSON logs
python tools/report.py

# 8. contract tests / official-style replay of the built package
python tests/test_model_package.py
python ea_sdk/replay.py --package submission/package --data data/train_benchmark_1.csv
```

A fresh feature cache is built on first use (``.cache/``, git-ignored). Settings for the
reported run are stored in ``reports/*.json``; each entry remembers the seed and the
fold boundaries it used.

## 4. Determinism

* ``reset(seed)`` seeds ``numpy`` and ``random``; inference itself is a deterministic
  function of ``window`` (no sampling, no state accumulation).
* Every search/fit script takes ``--seed``; the GA population, crossover/mutation draws
  and the random-search control all derive from it. ``reports/*.json`` records it.
* sklearn estimators are seeded with ``random_state=seed``; thread count is pinned to 2
  with ``n_jobs=2`` during search and ``n_jobs=1`` inside the package (predict time).

## 5. Cost measurements (2 vCPU sandbox, 60k synthetic rows)

| step | wall time | notes |
|---|---|---|
| feature matrix build (60k rows, 167 features) | 57 s | cached in `.cache/`, done once |
| one fitness evaluation (3 folds, 15k rows/fold, 0.5× ensembles) | 5–40 s | logit ~5 s, ExtraTrees ~2–15 s, HGB ~20–40 s |
| NSGA-II run (14 individuals × 9 generations) | ~35 min | 126 fits |
| random-search control (126 fits) | ~52 min | same folds, same budget |
| full-strength re-evaluation (`training/select.py`) | ~7 min | 4 candidates, all rows |
| `training/finalize.py` (fit + package + hold-out replay) | 94 s | includes the 12k-row replay |
| package inference (per row) | 5.4 ms | 12k rows in 70 s ≪ 20 min limit |
| package size | 1.33 MB (zip 1.32 MB) | HistGradientBoosting, 60 features |
| memory | < 400 MB peak | 2 cores |
| `tools/audit.py` | 7 s | metric identity + split audit + horizon estimate |
| `training/ablation_review.py` (9 variants x 3 folds) | 35 min | 5-fold CPCV confirmation adds ~20 min |
| `training/evaluate.py` (8 blocks, stride 3, ~20 variants) | 25 min | 4 s per fit at stride 1 |
| `training/tune_hgb.py` (24-point grid, 8 blocks) | 21 min | |
| derived column sets (collinearity + importance stability) | 21 min once | cached in `reports/derived_columns.json` |
