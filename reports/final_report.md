# Phase 1 report — three-class (-1/0/1) classification

_Generated 2026-12-09 17:51 by `tools/report.py` from the JSON logs in
`reports/`. Every number is reproducible with the commands in `docs/SETUP.md`._

## 1. Baselines

| model | AUC | Macro-F1 | score (mean) | score (product) | MCC |
|---|---|---|---|---|---|
| constant_-1 | 0.5000 | 0.2228 | 0.3614 | 0.1114 | 0.0000 |
| constant_0 | 0.5000 | 0.1702 | 0.3351 | 0.0851 | 0.0000 |
| constant_1 | 0.5000 | 0.0692 | 0.2846 | 0.0346 | 0.0000 |
| majority | 0.5000 | 0.1514 | 0.3257 | 0.0757 | 0.0000 |
| logit | 0.6894 | 0.5582 | 0.6238 | 0.3848 | 0.3864 |

Constant predictors are the floor: AUC is exactly 0.5 and Macro-F1 is low because two
classes are never predicted. `docs/METHODS.md` §1 explains why.

## 2. Model zoo (identical purged walk-forward folds)

| model | AUC | Macro-F1 | score | AUC*F1 | MCC | score std | fit time |
|---|---|---|---|---|---|---|---|
| logit | 0.6542 | 0.5175 | 0.5859 | 0.3393 | 0.3569 | 0.028 | 17s |
| rf | 0.6418 | 0.4883 | 0.5650 | 0.3148 | 0.3377 | 0.038 | 417s |
| extra | 0.6532 | 0.5130 | 0.5831 | 0.3353 | 0.3345 | 0.016 | 56s |
| hgb | 0.6355 | 0.5039 | 0.5697 | 0.3217 | 0.3334 | 0.038 | 239s |

## 3. Feature-family ablation

| feature set | #features | AUC | Macro-F1 | score |
|---|---|---|---|---|
| raw only | 17 | 0.6310 | 0.4805 | 0.5557 |
| raw+lag | 53 | 0.6281 | 0.4769 | 0.5525 |
| raw+z | 53 | 0.6682 | 0.5102 | 0.5892 |
| raw+mom | 53 | 0.6633 | 0.5079 | 0.5856 |
| raw+z+mom | 89 | 0.6797 | 0.5208 | 0.6003 |
| raw+z+mom+lag | 125 | 0.6717 | 0.5258 | 0.5987 |
| raw+z+mom+pos | 101 | 0.6811 | 0.5171 | 0.5991 |
| everything | 167 | 0.6696 | 0.5282 | 0.5989 |

## 4. Class imbalance handling

| variant | AUC | Macro-F1 | score | MCC |
|---|---|---|---|---|
| no balancing, argmax | 0.6516 | 0.4883 | 0.5699 | 0.3725 |
| balanced weights, argmax | 0.6857 | 0.5044 | 0.5951 | 0.3520 |
| balanced weights + tuned offsets | 0.6696 | 0.5282 | 0.5989 | 0.3857 |

## 5. Evolutionary search vs random search

**Champion** — model `hgb`, 60 features, walk-forward score 0.6092, fitness 0.5876 (parsimony penalty 0.0216), score std across folds 0.042.

```json
{
  "model": "hgb",
  "n_estimators": 131,
  "max_depth": 12,
  "learning_rate": 0.0616809426611288,
  "subsample": 0.5008123415975198,
  "colsample": 0.5922136785430658,
  "min_leaf": 49,
  "reg_lambda": 0.0010027732967233898,
  "max_features": 0.04041208737529407
}
```

| generation | best fitness | best score | mean fitness | Pareto front | fits so far | elapsed |
|---|---|---|---|---|---|---|
| 1 | 0.5753 | 0.6112 | 0.5517 | 2 | 28 | 517s |
| 2 | 0.5753 | 0.6112 | 0.5516 | 3 | 42 | 876s |
| 3 | 0.5753 | 0.6112 | 0.5464 | 4 | 56 | 1066s |
| 4 | 0.5804 | 0.6112 | 0.5457 | 3 | 70 | 1344s |
| 5 | 0.5804 | 0.6112 | 0.5432 | 3 | 84 | 1496s |
| 6 | 0.5804 | 0.6112 | 0.5524 | 3 | 98 | 1626s |
| 7 | 0.5876 | 0.6112 | 0.5595 | 2 | 112 | 1852s |
| 8 | 0.5876 | 0.6112 | 0.5656 | 2 | 126 | 2053s |

Top Pareto members (accuracy vs complexity):

| model | #features | score | fitness |
|---|---|---|---|
| hgb | 60 | 0.6092 | 0.5876 |
| hgb | 46 | 0.5830 | 0.5665 |

| searcher | fits | best score | best fitness | #features |
|---|---|---|---|---|
| NSGA-II | 126 | 0.6092 | 0.5876 | 60 |
| random search (same budget) | 126 | 0.6140 | 0.5641 | 139 |

Delta fitness (EA − random) = **+0.0235** → the evolutionary search wins. Matched budget of 126 fits each.

## 6. Full-strength re-evaluation of the search survivors

| candidate | model | #features | score | score std | AUC | Macro-F1 | fitness |
|---|---|---|---|---|---|---|---|
| ea_champion | hgb | 60 | 0.6097 | 0.045 | 0.6864 | 0.5329 | 0.5881 |
| ea_pareto_0 | hgb | 60 | 0.6097 | 0.045 | 0.6864 | 0.5329 | 0.5881 |
| random_best | hgb | 139 | 0.6071 | 0.058 | 0.6845 | 0.5296 | 0.5571 |
| reference_logit_allfeat | logit | 167 | 0.6035 | 0.037 | 0.6772 | 0.5297 | 0.5435 |
| ea_pareto_1 | hgb | 46 | 0.5917 | 0.049 | 0.6635 | 0.5199 | 0.5752 |

The GA scores genomes on a cheap proxy (subsampled rows, half-size ensembles). Survivors are re-scored here with full ensembles and all training rows on the same folds, so the final pick is not made on the proxy. Winner: **ea_champion** (score 0.6097, 60 features).

## 7. Shipped package and hold-out evaluation

* built 2026-12-09T17:50:17 from **ea_run.json champion**
* model: `hgb` with 60 features, package size 1.33 MB
* class offsets (log-prior shift −1/0/+1): [0.0, 0.426, 0.0]

Hold-out replay (`guide` split, purged, 288-row warm-up):

| metric | mean | std | mean ± std |
|---|---|---|---|
| auc | 0.6924 | 0.0000 | 0.6924 ± 0.0000 |
| macro_f1 | 0.5911 | 0.0000 | 0.5911 ± 0.0000 |
| score_mean | 0.6418 | 0.0000 | 0.6418 ± 0.0000 |
| score_product | 0.4093 | 0.0000 | 0.4093 ± 0.0000 |
| score_hmean | 0.6378 | 0.0000 | 0.6378 ± 0.0000 |
| mcc | 0.4060 | 0.0000 | 0.4060 ± 0.0000 |
| balanced_accuracy | 0.5840 | 0.0000 | 0.5840 ± 0.0000 |

Block 48000..60000 (5.078 ms/row, 66s total):

Confusion matrix (rows = truth, cols = predicted −1/0/1):

```
  [3182, 1442, 299]
  [871, 3272, 465]
  [183, 1093, 835]
```

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| -1 | 0.7512 | 0.6464 | 0.6948 | 4923 | 4236 |
| 0 | 0.5635 | 0.7101 | 0.6283 | 4608 | 5807 |
| 1 | 0.5222 | 0.3955 | 0.4501 | 2111 | 1599 |

Prediction distribution: {'-1': 4236, '0': 5807, '1': 1599}  |  truth: {'-1': 4923, '0': 4608, '1': 2111}  |  accuracy 0.6261

## 8. Conclusions

* Validation is purged and back-to-front only; the final hold-out tail is touched once.
* Features are causal by construction (train and inference share one implementation) and
  every preprocessing statistic is fitted on training rows and stored in `artifacts/`.
* The score is driven by the hard-label operating point, so decision offsets are tuned on
  validation data under the same metric the leaderboard uses.
* The package is deterministic given `reset(seed)`, CPU only, dependency-free beyond the
  pre-installed stack, and small (see the size above).
