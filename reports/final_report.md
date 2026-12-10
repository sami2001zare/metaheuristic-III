# Phase 1 report — three-class (-1/0/1) classification

_Generated 2026-12-10 16:08 by `tools/report.py` from the JSON logs in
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

* built 2026-12-10T16:05:09 from **selection.json (mask converted by name)**
* model: `hgb` with 60 features, package size 1.33 MB
* class offsets (log-prior shift −1/0/+1): [0.0, 0.426, 0.0]

Hold-out replay (`guide` split, purged, 288-row warm-up):

| metric | mean | std | mean ± std |
|---|---|---|---|
| auc | 0.6909 | 0.0000 | 0.6909 ± 0.0000 |
| macro_f1 | 0.5890 | 0.0000 | 0.5890 ± 0.0000 |
| score_mean | 0.6400 | 0.0000 | 0.6400 ± 0.0000 |
| score_product | 0.4069 | 0.0000 | 0.4069 ± 0.0000 |
| score_hmean | 0.6359 | 0.0000 | 0.6359 ± 0.0000 |
| mcc | 0.4092 | 0.0000 | 0.4092 ± 0.0000 |
| balanced_accuracy | 0.5810 | 0.0000 | 0.5810 ± 0.0000 |

Block 48000..60000 (5.25 ms/row, 69s total):

Confusion matrix (rows = truth, cols = predicted −1/0/1):

```
  [3129, 1524, 270]
  [807, 3398, 403]
  [167, 1163, 781]
```

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| -1 | 0.7626 | 0.6356 | 0.6933 | 4923 | 4103 |
| 0 | 0.5584 | 0.7374 | 0.6356 | 4608 | 6085 |
| 1 | 0.5371 | 0.3700 | 0.4381 | 2111 | 1454 |

Prediction distribution: {'-1': 4103, '0': 6085, '1': 1454}  |  truth: {'-1': 4923, '0': 4608, '1': 2111}  |  accuracy 0.6277

## 8. Audit: metrics, splits, label span

**Metric identity** (200 random prediction sets):

| comparison | max abs diff |
|---|---|
| auc_vs_sklearn | 2.22e-16 |
| auc_vs_closed_form | 2.22e-16 |
| f1_vs_sklearn | 2.22e-16 |
| mcc_vs_sklearn | 0.00e+00 |

→ hard-label OVR AUC == mean per-class (TPR+TNR)/2 == balanced accuracy.

**Splitter purging:**

| splitter | check |
|---|---|
| walk_forward | {'folds': 4, 'purged': True, 'min_gap': 600} |
| walk_forward_horizon | {'folds': 4, 'purged': True} |
| purged_kfold | {'folds': 4, 'purged': True, 'embargo': 100} |
| guide_baseline | {'train_end': 47399, 'val_start': 48000, 'gap': 600, 'matches_guide_snippet': True} |

→ all purged: **True**.

**Label span:** proxy column `ma_gap`, mutual information peaks at k=99 (MI 0.518); 90 % of peak reached at **78 bars**. The 600-row purge is therefore longer than the label window.

## 9. Leakage self-check

Strongest **past-only** single features vs the label:

| feature | one-vs-rest AUC |
|---|---|
| ma_gap__z100 | 0.625 |
| trend_50__z100 | 0.622 |
| ma_gap__mom60 | 0.620 |
| ma_gap__pos50 | 0.618 |
| trend_50__mom60 | 0.616 |
| range_pos__z100 | 0.611 |
| trend_50__raw | 0.611 |
| range_pos__raw | 0.611 |

Chance level from shuffled labels: **0.502**. Mechanical leakage suspected: **False**.

The label is a *forward* quantity (triple barrier), so by construction it correlates with the future path — that correlation is the target, not a leak, and no feature can use it:

| audit-only quantity | corr with label |
|---|---|
| future 12-bar return | +0.604 |
| future 30-bar return | +0.735 |
| future 78-bar return | +0.735 |
| future 120-bar return | +0.597 |

## 10. Review proposals A/B (purged walk-forward)

| variant | #feat | AUC | Macro-F1 | score | std | MCC | time |
|---|---|---|---|---|---|---|---|
| reference | 60 | 0.6886 | 0.5389 | 0.6137 | 0.048 | 0.3802 | 117s |
| calibrated | 60 | 0.6886 | 0.5389 | 0.6137 | 0.048 | 0.3802 | 114s |
| threshold_decision | 60 | 0.6917 | 0.5377 | 0.6147 | 0.049 | 0.3816 | 117s |
| weights_only | 60 | 0.6841 | 0.5277 | 0.6059 | 0.049 | 0.3641 | 115s |
| weights+threshold | 60 | 0.6834 | 0.5265 | 0.6050 | 0.048 | 0.3632 | 135s |
| weights+threshold_no_newfeat | 60 | 0.6834 | 0.5265 | 0.6050 | 0.048 | 0.3632 | 121s |
| weights+threshold_newfeat_only | 44 | 0.6422 | 0.4548 | 0.5485 | 0.046 | 0.2694 | 86s |
| no_new_features_ref | 60 | 0.6886 | 0.5389 | 0.6137 | 0.048 | 0.3802 | 117s |
| regime_split | 60 | 0.6813 | 0.5283 | 0.6048 | 0.048 | 0.3611 | 63s |

Δ score vs `reference`: **calibrated** +0.0000, **threshold_decision** +0.0010, **weights_only** -0.0078, **weights+threshold** -0.0088, **weights+threshold_no_newfeat** -0.0088, **weights+threshold_newfeat_only** -0.0652, **no_new_features_ref** +0.0000, **regime_split** -0.0089

## 11. CPCV confirmation of the decision rule

CPCV with 6 folds (purged 600 rows, 100-row embargo):

| variant | #feat | AUC | Macro-F1 | score | std |
|---|---|---|---|---|---|
| reference | 60 | 0.6781 | 0.5573 | 0.6177 | 0.006 |
| threshold_decision | 60 | 0.6749 | 0.5599 | 0.6174 | 0.007 |

## 12. Conclusions

* Validation is purged and back-to-front only; the final hold-out tail is touched once.
* Features are causal by construction (train and inference share one implementation) and
  every preprocessing statistic is fitted on training rows and stored in `artifacts/`.
* The score is driven by the hard-label operating point, so decision offsets are tuned on
  validation data under the same metric the leaderboard uses.
* The package is deterministic given `reset(seed)`, CPU only, dependency-free beyond the
  pre-installed stack, and small (see the size above).
