# 1. What the score really is

The leaderboard metric is built **only from the model's integer output** (guide §5):

| metric | definition used here |
|---|---|
| `AUC` | one-vs-rest ROC-AUC per class, computed on hard labels, macro-averaged; a class absent from the truth contributes 0.5 |
| `Macro-F1` | unweighted mean of the three per-class F1 scores; a class never predicted scores 0 |
| `score` | combination of the two (formula not published — mean is assumed, product and harmonic mean are logged too) |
| `MCC` | tie-break only |
| balanced accuracy, confusion matrix | reported only |

With hard labels an ROC curve collapses to a single operating point, so per class

```
AUC_c = (Recall_c + Specificity_c) / 2
```

i.e. AUC is *balanced accuracy* seen one-vs-rest. Consequences that shaped every design
decision:

1. There is no "threshold-free" AUC to exploit — the decision rule **is** the model's
   operating point, and moving it trades recall for specificity.
2. A model that always predicts one class gets `AUC = 0.5` and a tiny Macro-F1 (two F1s
   are zero), so ignoring a class is heavily punished by both components.
3. Tuning class offsets on validation data is the main lever: it moves the operating point
   of all three OVR problems at once. We optimise `(AUC + F1) / 2` plus `0.05 * MCC`.

`ea_sdk/metrics.py` implements exactly this; `ea_sdk/replay.py` replays a package row by
row and prints these numbers.

# 2. Validation design (why not k-fold)

Labels are triple-barrier outcomes: the label of row *t* is decided by prices in
`(t, t + H]`. Two neighbouring rows therefore share almost all of their label window.
Random/shuffled splits leak the answer, and even a chronological split leaks across its
boundary.

* **Chronological split with purge** (guide baseline): last 20 % evaluated, 600 rows
  before it dropped from both sides. `ea_sdk/splits.guide_baseline_split` reproduces it.
* **Purged walk-forward** (used for search): the search region is cut into consecutive,
  non-overlapping evaluation blocks; training is everything before `block_start - 600`,
  and any training row with `t + horizon > block_start` is additionally dropped
  (`training/experiments.py::get_folds`). Expanding window by default, rolling available.
* **Purged K-fold + embargo** (`ea_sdk/splits.purged_kfold`) is available for robustness
  checks on data with more than one regime; rows in the embargo window after a block are
  removed from training.
* **Final hold-out**: the last 20 % of the file is *never* used for fitting, feature
  selection, search or offset tuning. It is replayed once by `training/finalize.py`
  through the shipped package, with the 288-row warm-up and the 600-row gap of the guide.
  Every number produced by the search is therefore an in-sample-of-search estimate; the
  hold-out number is the only unbiased one.
* Each evaluation block is treated like an independent graded set: predictions for the
  first 288 rows are computed and validated but excluded from scoring.

# 3. Feature engineering

All inputs are the file's own columns; nothing is derived from `label` (the feature code
receives a frame with `label` and `time` excluded — `training/data.py::train_columns`).
Families (see `docs/MODEL_CARD.md` for the exact list):

| family | rationale | example |
|---|---|---|
| `raw`, `d1`, `lag1-3` | level and short-term change; lagged values encode serial dependence | `rsi_14`, `Δrsi_14` |
| `z20/100/250` | relative, stationary measure of how extreme the input is versus its own recent history (the guide asks for relative rather than raw quantities) | `(x_t - mean_20) / std_20` |
| `pos50` | where the price sits inside the recent range — momentum vs mean-reversion context | `(x - min_50)/(max_50 - min_50)` |
| `mom5/20/60` | multi-horizon momentum, the classic predictor of barrier hits | `x_t - x_{t-20}` |
| `vr` | volatility regime: short vs long realised vol | `std_20 / std_100` |
| `xsec__*` | market state: cross-sectional mean/dispersion of standardised inputs — high dispersion = idiosyncratic regime | mean of z-scores |
| `time__*` | session effects: time-of-day, day-of-week, bar spacing (irregular sampling), "session open" flag | `sin(2π·tod/1440)` |

Lookbacks `5, 20, 50, 60, 100, 250` are all smaller than the 288-row warm-up, so the full
feature vector exists at the first scored row. Nothing is centred, nothing is shifted
forward, no statistic is computed over the whole dataset.

# 4. Models benchmarked

| family | why it is in the matrix | result (synthetic run, see §6) |
|---|---|---|
| constant (-1 / 0 / 1), majority class | floor: AUC 0.5 by construction, low F1 | score ≈ 0.28–0.37 |
| logistic regression (L2, balanced, scaled) | fast, interpretable baseline; also a strong model on already-standardised inputs | 0.586 (4-fold) |
| RandomForest (balanced_subsample) | robust non-linear baseline, bagging handles noise | 0.565 |
| ExtraTrees | randomised splits: lower variance, ~10× cheaper to fit than RF at 167 features | 0.583 |
| HistGradientBoosting (sklearn's LightGBM-style GBDT) | boosting usually wins on tabular data; histogram binning keeps RAM low | 0.570 |
| XGBoost / LightGBM | available in `core.EXTENDED_ZOO` for research, **excluded from the package** (extra download, size, and no gain worth the risk) | — |
| deep / sequence models | rejected: 2 CPU cores, 20-minute row-by-row inference, tabular features; a GBDT captures the same interactions | — |

Resource rules applied everywhere: `n_jobs=2` during search, `n_jobs=1` inside the package,
CPU only, no network at inference, package < 200 MB (actual size is reported by
`training/finalize.py`).

# 5. Evolution vs random search

* Genome = 21 boolean switches (9 feature families × 12 input columns are encoded as
  `fam:*` and `col:*` groups, 21 bits) + 8 mixed hyper-parameters (model choice,
  `n_estimators`, `max_depth`, learning rate, subsample, colsample, min-leaf, L2).
* Fitness = mean purged-walk-forward score − 0.06 × (active features / total features).
* Second objective = number of active features, so the population keeps cheap models on
  the Pareto front and the analyst can pick a smaller model at equal accuracy.
* NSGA-II: binary tournament on (rank, crowding distance), uniform crossover
  (`p=0.7`), per-gene mutation (`p=0.2`), elitist (μ+λ) survival — implemented from
  scratch in `training/ea.py` (~250 lines, no DEAP dependency).
* Control: `RandomSearchControl` draws genomes uniformly with the same number of fits and
  the same fold set. Comparing the two answers the scientific question the project asks
  ("does the EA earn its keep?") on *this* data rather than by citation.
* Anti-overfitting: fitness is an average over several folds, the search only sees the
  first 80 % of rows, and the champion is judged once on the untouched tail. All numbers
  and seeds are written to `reports/ea_run.json` and `reports/final_model.json`.

# 6. Results from the reported run

> **Data caveat.** The course training file is not in this repository. The numbers below
> come from the synthetic stand-in produced by `tools/make_synthetic_data.py`
> (60 000 rows, 12 inputs, labels `-1: 27 205 / 0: 25 108 / 1: 7 617`, 2 % of feature cells
> missing, 70 unlabelled tail rows). They validate the *pipeline* — leakage, resources,
> determinism, package contract, comparative behaviour of the search — and are **not** a
> leaderboard claim. With the real CSV the same commands produce the real numbers.

Folds: 3 purged walk-forward blocks inside the first 80 % of the rows
(`[28800, 35200)`, `[35200, 41600)`, `[41600, 48000)`, 600-row purge, 288-row warm-up
dropped from scoring); 4-fold variants are recorded in `reports/experiments.jsonl`.

### Baselines and model zoo

| model | AUC | Macro-F1 | score | MCC |
|---|---|---|---|---|
| constant −1 / 0 / 1 | 0.5000 | 0.223 / 0.170 / 0.069 | 0.361 / 0.335 / 0.285 | 0 |
| logistic regression | **0.6894** | **0.5582** | **0.6238** | **0.3864** |
| ExtraTrees | 0.6532 | 0.5130 | 0.5831 | 0.3345 |
| HistGradientBoosting | 0.6355 | 0.5039 | 0.5697 | 0.3334 |
| RandomForest | 0.6418 | 0.4883 | 0.5650 | 0.3377 |

On this data the regularised linear model is the strongest *default*, and the boosted
model needs tuning to catch up — which is exactly why the search was worth running.
RandomForest was dropped from the search zoo: at 167 features it took 35–80 s per fit
versus 1–13 s for ExtraTrees (same bagging family, randomised split points), so it
consumed 3.5× the evaluation budget.

### Feature-family ablation (RandomForest, 3 folds)

| feature set | #features | AUC | Macro-F1 | score |
|---|---|---|---|---|
| raw only | 17 | 0.6310 | 0.4805 | 0.5557 |
| raw + lags | 53 | 0.6281 | 0.4769 | 0.5525 |
| raw + z-scores | 53 | 0.6682 | 0.5102 | 0.5892 |
| raw + momentum | 53 | 0.6633 | 0.5079 | 0.5856 |
| raw + z + momentum | 89 | **0.6797** | 0.5208 | **0.6003** |
| raw + z + momentum + lags | 125 | 0.6717 | 0.5258 | 0.5987 |
| raw + z + momentum + range position | 101 | 0.6811 | 0.5171 | 0.5991 |
| everything | 167 | 0.6696 | 0.5282 | 0.5989 |

Relative (z-score / momentum) features add ~+0.045 score over raw values; lags add nothing
beyond them; going from 89 to 167 features *hurts* AUC — the parsimony penalty in the
fitness is therefore justified.

### Imbalance handling (RandomForest, same folds)

| variant | AUC | Macro-F1 | score | MCC |
|---|---|---|---|---|
| no balancing, argmax | 0.6516 | 0.4883 | 0.5699 | 0.3725 |
| balanced class weights, argmax | 0.6857 | 0.5044 | 0.5951 | 0.3520 |
| balanced weights + tuned offsets | 0.6696 | **0.5282** | **0.5989** | **0.3857** |

Weighting buys the rare class (`+1`: 13 % of rows) a lot of recall; the offset search then
trades a little AUC back for the best Macro-F1, and the combined score improves in every
step. This is the direct consequence of the hard-label metric analysed in §1: the operating
point must be chosen, and it should be chosen on the same objective the grader uses.

### Evolutionary search vs random search (126 fits each)

| searcher | best proxy fitness | proxy score | #features |
|---|---|---|---|
| NSGA-II | **0.5876** | 0.6092 | **60** |
| random search | 0.5641 | 0.6140 | 139 |

The GA reaches a higher *fitness* (score minus parsimony) with less than half the features
and improves its best generation over the run (0.5753 → 0.5876); the random control found a
higher raw score with 139 features but a lower penalised fitness. Re-scored at full strength
on all rows with full ensembles (`training/select.py`):

| candidate | model | #features | score (mean ± std over folds) |
|---|---|---|---|
| **EA champion** | HGB | 60 | **0.6097 ± 0.045** |
| random-search best | HGB | 139 | 0.6071 ± 0.058 |
| all features, logit | logit | 167 | 0.6035 ± 0.037 |
| EA Pareto (compact) | HGB | 46 | 0.5917 ± 0.049 |

So the honest verdict: evolution produced the best *and* smallest model, but the margin over
a matched-budget random search is small (+0.003 score, within one fold standard deviation)
and the main practical win is the 2.3× smaller feature set. That is reported as such rather
than over-sold.

### Hold-out (last 20 % of rows, never used for fitting or search)

Replayed row-by-row through the zipped package, 288-row warm-up, 600-row gap:

| metric | value |
|---|---|
| one-vs-rest AUC (hard labels) | 0.6924 |
| Macro-F1 | 0.5911 |
| **score (mean of AUC, F1)** | **0.6418** |
| MCC | 0.4060 |
| balanced accuracy | 0.5840 |
| inference cost | 5.4 ms/row (12 000 rows in 70 s) |

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| −1 | 0.751 | 0.646 | 0.695 | 4923 | 4236 |
| 0 | 0.563 | 0.710 | 0.628 | 4608 | 5807 |
| +1 | 0.522 | 0.396 | 0.450 | 2111 | 1599 |

The hold-out score is *above* the walk-forward estimate (0.64 vs 0.61), and the internal
offset-tuning estimate (0.603) sits below it — no sign that the search overfitted its folds.
The remaining weak spot is the rare `+1` class: its recall is 0.40 and every extra point of
F1 there is worth 1/6 of the Macro-F1 component.
