# Model card — `benchmark_1` three-class classifier

## What the model does

For every row of the hidden test file the package outputs exactly one integer label:

| label | meaning (guide §1) |
|---|---|
| `-1` | if a long position were opened at this bar, the stop-loss would be touched before the take-profit |
| `0`  | neither barrier is touched before the end of the evaluation window (a real class, not "missing") |
| `1`  | the take-profit is touched first |

The first 288 rows of every evaluation block are warm-up (outputs required, not scored).

**Shipped model:** one HistGradientBoostingClassifier (104 features, GA-tuned, offset decision
rule). An HGBM + logistic soft-voting ensemble was evaluated in round 4 and **not adopted**:
although it beat the single model on the eight purged search-region blocks (+0.017, Holm 0.011),
the advantage did not transfer to the untouched hold-out (+0.003 / −0.019 under two offset
protocols). See `docs/ROUND4.md`. The package template and `training/finalize.py --members
hgb,logit` fully support the two-member variant, so switching is a one-command change.

## Package contents

```
manifest.json          schema_version / benchmark_id / entrypoint / artifacts_dir / requirements
model.py               class Model: __init__(artifacts_dir), reset(seed), update(window, now) -> int
artifacts/model.joblib a fitted sklearn Pipeline: SimpleImputer(median) [+ StandardScaler] + classifier
artifacts/features.json  selected feature names, fitted NaN fills, raw-input mean/std,
                         class offsets of the decision rule, the model file name
requirements.txt       pinned numpy/pandas/scikit-learn/scipy/joblib versions
```

`__init__` loads both artifacts from `artifacts_dir` and nothing else; there is no file
I/O, no network access, no subprocess and no randomness at prediction time.

## Features (all causal, all computed by `model.py` itself)

Inputs are the file's own columns (already returns / z-scores / volatilities). For every
input column the package derives, using at most the last 250 rows of `window`:

* `raw`, `lag1..3`, first difference `d1`
* rolling z-scores `z20`, `z100`, `z250` — `(x_t - mean) / std` over the trailing window
* position in the 50-bar range `pos50`
* momentum `mom5`, `mom20`, `mom60` — `x_t - x_{t-N}`
* volatility ratio `vr` — 20-bar std / 100-bar std

plus market-state features (`xsec__mean`, `xsec__disp`, `xsec__dmean`, `xsec__vr`,
`xsec__absmean`: cross-sectional mean/dispersion of standardised inputs, a proxy for the
current regime) and calendar features (`tod_sin/cos`, `dow_sin/cos`, `dt_log` = log bar
spacing, `gap` = "this bar follows an unusually long gap", i.e. a session open).

With 12 input columns this is 167 candidate features. The evolutionary search selects the
final subset; the champion's feature list is stored in `artifacts/features.json`.

**Lookahead safety.** `package_template/model.py::compute_last_row` is the *only*
implementation of the feature transform: `training/data.py` imports that exact file to
build the offline matrix, so train/inference parity is structural, not aspirational. All
windows are backward-looking (`x_t - x_{t-N}`, trailing `nanmean`), the largest lookback is
250 < 288, therefore every feature is fully defined from the first scored row. The
`test_no_lookahead_features` test asserts that appending future rows cannot change an
already-emitted feature row.

## Decision rule

The classifier emits probabilities for `(-1, 0, 1)`. The hard label is

```
pred = argmax_k [ log p_k + offset_k ]        offsets = (a, b, 0)
```

Because the official AUC is computed on hard labels only, thresholds are the *only*
handle on the score: `offset` down-weights the majority class so that the two other
classes keep predicting, which is what both OVR-AUC and Macro-F1 reward. `(a, b)` is
tuned **offline** on validation rows only (coarse grid + Nelder-Mead on the official score
with MCC as a tie-break), then frozen into `artifacts/features.json`.

## Training / selection protocol

1. **Search region** = first 80 % of labelled rows. **Hold-out** = last 20 %, used once.
2. Inside the search region: purged walk-forward folds — expanding window, consecutive
   evaluation blocks, a 600-row purge gap before each block (and `t + horizon <= block
   start` on training rows), evaluation block = the self-contained unit the grader replays
   (288-row warm-up dropped from scoring).
3. Baselines → model zoo → feature-family ablation → imbalance variants are logged to
   `reports/experiments.jsonl`.
4. NSGA-II (population 14, 8 generations, mixed binary/real genome, two objectives:
   walk-forward score minus a 6 % parsimony penalty, and feature count) is run on the
   folds; a random search with the *same number of fits* is the control arm.
5. The champion is refit on all search-region rows, offsets retuned on its last 20 %, the
   package is written and finally replayed row-by-row on the untouched hold-out tail.

Preprocessing is fitted only on training rows in every fold and once more for the shipped
artifact (sklearn `SimpleImputer`/`StandardScaler` inside the pipeline), so inference reuses
exactly the fitted statistics.

## Known limitations

* Unlabelled rows (the file's tail) are excluded from fitting and scoring, never imputed.
* The 288-row warm-up is *not* used for training but predictions there are valid integers
  (0 when features are still undefined).
* The exact leaderboard formula (`mean`, `product` or harmonic mean of AUC/F1) is not
  published. Selection optimises the mean; `score_product` and `score_hmean` are logged for
  every fold so the ranking can be re-checked under the other two definitions.
* Only one hyper-parameter search is run per dataset; if the search region is short the
  GA can overfit its fitness. The hold-out replay in `reports/final_model.json` is the
  guard, and it is the number to trust.
* Data used for the reported run is the synthetic stand-in unless the real
  `data/train_benchmark_1.csv` was supplied (see `docs/SETUP.md`).
