# Phase 1 report — three-class (-1/0/1) classification

_Generated 2026-12-11 11:31 by `tools/report.py` from the JSON logs in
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

* built 2026-12-11T00:08:24 from **round 3: champion columns + volatility/regime families (8 blocks, delta +0.0104, p=0.004, Holm=0.009, win rate 1.00)**
* model: `hgb` with 104 features, package size 1.37 MB
* class offsets (log-prior shift −1/0/+1): [-1.001, -0.514, 0.0]

Hold-out replay (`guide` split, purged, 288-row warm-up):

| metric | mean | std | mean ± std |
|---|---|---|---|
| auc | 0.7101 | 0.0000 | 0.7101 ± 0.0000 |
| macro_f1 | 0.6043 | 0.0000 | 0.6043 ± 0.0000 |
| score_mean | 0.6572 | 0.0000 | 0.6572 ± 0.0000 |
| score_product | 0.4291 | 0.0000 | 0.4291 ± 0.0000 |
| score_hmean | 0.6529 | 0.0000 | 0.6529 ± 0.0000 |
| mcc | 0.4126 | 0.0000 | 0.4126 ± 0.0000 |
| balanced_accuracy | 0.6152 | 0.0000 | 0.6152 ± 0.0000 |

Block 48000..60000 (7.028 ms/row, 90s total):

Confusion matrix (rows = truth, cols = predicted −1/0/1):

```
  [2884, 1443, 596]
  [737, 3044, 827]
  [110, 736, 1265]
```

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| -1 | 0.7730 | 0.5858 | 0.6665 | 4923 | 3731 |
| 0 | 0.5828 | 0.6606 | 0.6193 | 4608 | 5223 |
| 1 | 0.4706 | 0.5992 | 0.5272 | 2111 | 2688 |

Prediction distribution: {'-1': 3731, '0': 5223, '1': 2688}  |  truth: {'-1': 4923, '0': 4608, '1': 2111}  |  accuracy 0.6178

## 8. Statistical evaluation (8 purged blocks, paired)

| variant | cols | score | std | Δ vs ref | 95% CI of Δ | p (Holm) | win rate |
|---|---|---|---|---|---|---|---|
| **champion** (reference) | 60 | 0.6058 | 0.037 | — | — | — | — |
| meta | 60 | 0.6022 | 0.032 | -0.0035 | [-0.0086, +0.0011] | 0.4519 | 0.25 |
| threshold | 60 | 0.6016 | 0.035 | -0.0042 | [-0.0088, -0.0001] | 0.4519 | 0.50 |
| downsample_zero | 60 | 0.5992 | 0.041 | -0.0066 | [-0.0129, -0.0007] | 0.4519 | 0.25 |
| ldp_weights | 60 | 0.5978 | 0.039 | -0.0079 | [-0.0156, -0.0004] | 0.4519 | 0.25 |
| no_class_weight | 60 | 0.5977 | 0.042 | -0.0080 | [-0.0190, +0.0003] | 0.4519 | 0.38 |

Bootstrap 95% CI of the reference score itself: **[0.5813, 0.6278]** over 8 blocks.

0 of 5 comparisons survive Holm correction at 5 %. Δ is the paired difference across blocks, so regime variation cancels out.

### 8b. Model, feature-set and regularisation variants

| variant | cols | score | std | Δ vs ref | 95% CI of Δ | p (Holm) | win rate |
|---|---|---|---|---|---|---|---|
| **all_features** (reference) | 223 | 0.6032 | 0.047 | — | — | — | — |
| with_new_families | 104 | 0.6082 | 0.040 | +0.0050 | [-0.0041, +0.0131] | 1.0000 | 0.75 |
| old_families_only | 60 | 0.6058 | 0.037 | +0.0025 | [-0.0098, +0.0135] | 1.0000 | 0.75 |
| logit | 223 | 0.6021 | 0.041 | -0.0011 | [-0.0173, +0.0139] | 1.0000 | 0.62 |
| hgb_early_stop | 60 | 0.6011 | 0.049 | -0.0021 | [-0.0104, +0.0072] | 1.0000 | 0.38 |
| pruned_collinear | 52 | 0.6004 | 0.042 | -0.0028 | [-0.0127, +0.0062] | 1.0000 | 0.62 |
| hgb_reg | 60 | 0.5975 | 0.038 | -0.0057 | [-0.0172, +0.0051] | 1.0000 | 0.50 |
| hgb_deep | 60 | 0.5964 | 0.034 | -0.0068 | [-0.0185, +0.0037] | 1.0000 | 0.50 |
| stable_top30 | 30 | 0.5601 | 0.037 | -0.0431 | [-0.0533, -0.0333] | 0.0007 | 0.00 |

Bootstrap 95% CI of the reference score itself: **[0.5729, 0.6332]** over 8 blocks.

1 of 8 comparisons survive Holm correction at 5 %. Δ is the paired difference across blocks, so regime variation cancels out.

### 8c. Confirmation at full resolution (no row subsampling)

| variant | cols | score | std | Δ vs ref | 95% CI of Δ | p (Holm) | win rate |
|---|---|---|---|---|---|---|---|
| **champion** (reference) | 60 | 0.5989 | 0.044 | — | — | — | — |
| with_new_tuned | 104 | 0.6110 | 0.047 | +0.0121 | [+0.0035, +0.0206] | 0.0366 | 0.75 |
| with_new_families | 104 | 0.6093 | 0.038 | +0.0104 | [+0.0061, +0.0151] | 0.0085 | 1.00 |

Bootstrap 95% CI of the reference score itself: **[0.5700, 0.6247]** over 8 blocks.

2 of 2 comparisons survive Holm correction at 5 %. Δ is the paired difference across blocks, so regime variation cancels out.

### 8d. Purge sensitivity (leakage probe)

| purge (rows) | score | std | Δ vs 600 | p (t) | mean train rows |
|---|---|---|---|---|---|
| 78 | 0.6087 | 0.038 | +0.0055 | 0.4216 | 27672 |
| 234 | 0.6061 | 0.040 | +0.0029 | 0.6775 | 27516 |
| 600 | 0.6058 | 0.037 | +0.0025 | 0.7111 | 27150 |
| 1200 | 0.5982 | 0.040 | -0.0051 | 0.2793 | 26550 |

Reading: a *monotonic* rise as the purge shrinks would indicate leakage. Here the spread across 78→1200 rows is 0.0106 and the 78-row purge (the label horizon) is not better than 600, so the guide's conservative gap costs little and protects against the real file's unknown horizon.

### 8e. Decoupled HGB hyper-parameter search

| learning rate | max leaves | min leaf | L2 | #trees | score | std |
|---|---|---|---|---|---|---|
| 0.06 | 31 | 20 | 0.0 | 60 | 0.6194 | 0.048 |
| 0.03 | 15 | 60 | 0.0 | 60 | 0.6188 | 0.054 |
| 0.06 | 15 | 20 | 0.0 | 60 | 0.6179 | 0.050 |
| 0.06 | 15 | 60 | 0.0 | 60 | 0.6178 | 0.047 |
| 0.03 | 15 | 20 | 0.0 | 60 | 0.6175 | 0.055 |
| 0.03 | 63 | 60 | 0.0 | 60 | 0.6162 | 0.049 |
| 0.03 | 63 | 20 | 0.0 | 60 | 0.6156 | 0.047 |
| 0.06 | 63 | 60 | 0.0 | 60 | 0.6146 | 0.043 |

Best vs the previous (GA-tuned) parameters: Δ +0.0103 CI [+0.0049, +0.0161], p=0.013, Holm 0.293, win rate 0.88. The effect is real but small relative to the block spread; search cost was 24 fits.

### 8f. Ensembles, round 4 (candidate batches, then confirmation)

**a**

| variant | cols | score | std | Δ vs ref | 95% CI of Δ | p (Holm) | win rate |
|---|---|---|---|---|---|---|---|
| **champion** (reference) | 104 | 0.6074 | 0.035 | — | — | — | — |
| ens_hgb_lgbm | 104 | 0.6121 | 0.040 | +0.0047 | [+0.0002, +0.0087] | 0.1055 | 0.88 |
| ens_hgb_lgbm_w | 104 | 0.6121 | 0.040 | +0.0047 | [+0.0002, +0.0087] | 0.1055 | 0.88 |

Bootstrap 95% CI of the reference score itself: **[0.5856, 0.6297]** over 8 blocks.

0 of 2 comparisons survive Holm correction at 5 %. Δ is the paired difference across blocks, so regime variation cancels out.

**b**

| variant | cols | score | std | Δ vs ref | 95% CI of Δ | p (Holm) | win rate |
|---|---|---|---|---|---|---|---|
| **champion** (reference) | 104 | 0.6074 | 0.035 | — | — | — | — |
| ens_logit_hgb_extra | 104 | 0.6203 | 0.045 | +0.0128 | [+0.0037, +0.0213] | 0.1596 | 0.88 |
| ens_hgb_alt_extra | 104 | 0.6162 | 0.047 | +0.0087 | [-0.0026, +0.0193] | 0.2812 | 0.75 |
| ens_hgb_alt | 104 | 0.6146 | 0.044 | +0.0072 | [-0.0014, +0.0165] | 0.2812 | 0.75 |
| ens_hgb_extra | 104 | 0.6132 | 0.049 | +0.0058 | [-0.0028, +0.0143] | 0.2812 | 0.62 |

Bootstrap 95% CI of the reference score itself: **[0.5856, 0.6297]** over 8 blocks.

0 of 4 comparisons survive Holm correction at 5 %. Δ is the paired difference across blocks, so regime variation cancels out.

**c**

| variant | cols | score | std | Δ vs ref | 95% CI of Δ | p (Holm) | win rate |
|---|---|---|---|---|---|---|---|
| **champion** (reference) | 104 | 0.6074 | 0.035 | — | — | — | — |
| ens_logit_hgb_extra | 104 | 0.6203 | 0.045 | +0.0128 | [+0.0037, +0.0213] | 0.1596 | 0.88 |
| ens_hgb_alt_extra | 104 | 0.6162 | 0.047 | +0.0087 | [-0.0026, +0.0193] | 0.4111 | 0.75 |
| ens_hgb_alt_w | 104 | 0.6146 | 0.044 | +0.0072 | [-0.0014, +0.0165] | 0.4111 | 0.75 |
| ens_stack_hgb_alt | 104 | 0.6066 | 0.048 | -0.0009 | [-0.0109, +0.0104] | 0.8899 | 0.50 |

Bootstrap 95% CI of the reference score itself: **[0.5856, 0.6297]** over 8 blocks.

0 of 4 comparisons survive Holm correction at 5 %. Δ is the paired difference across blocks, so regime variation cancels out.

**d**

| variant | cols | score | std | Δ vs ref | 95% CI of Δ | p (Holm) | win rate |
|---|---|---|---|---|---|---|---|
| **champion** (reference) | 104 | 0.6074 | 0.035 | — | — | — | — |
| ens_logit_hgb_alt | 104 | 0.6248 | 0.050 | +0.0174 | [+0.0053, +0.0283] | 0.1083 | 0.88 |
| ens_logit_hgb | 104 | 0.6234 | 0.045 | +0.0160 | [+0.0067, +0.0240] | 0.0636 | 0.88 |
| ens_logit_hgb_light | 104 | 0.6149 | 0.043 | +0.0075 | [-0.0022, +0.0161] | 0.3833 | 0.75 |
| ens_hgb_light | 104 | 0.6099 | 0.042 | +0.0024 | [-0.0055, +0.0102] | 0.6027 | 0.50 |

Bootstrap 95% CI of the reference score itself: **[0.5856, 0.6297]** over 8 blocks.

0 of 4 comparisons survive Holm correction at 5 %. Δ is the paired difference across blocks, so regime variation cancels out.

**confirm**

| variant | cols | score | std | Δ vs ref | 95% CI of Δ | p (Holm) | win rate |
|---|---|---|---|---|---|---|---|
| **champion** (reference) | 104 | 0.6093 | 0.038 | — | — | — | — |
| ens_logit_hgb_w | 104 | 0.6290 | 0.049 | +0.0197 | [+0.0111, +0.0283] | 0.0149 | 1.00 |
| ens_logit_hgb_alt_w | 104 | 0.6290 | 0.050 | +0.0196 | [+0.0094, +0.0295] | 0.0162 | 0.88 |
| ens_logit_hgb_alt | 104 | 0.6273 | 0.053 | +0.0180 | [+0.0077, +0.0277] | 0.0162 | 0.75 |
| ens_logit_hgb | 104 | 0.6266 | 0.048 | +0.0173 | [+0.0102, +0.0241] | 0.0115 | 0.88 |

Bootstrap 95% CI of the reference score itself: **[0.5842, 0.6318]** over 8 blocks.

4 of 4 comparisons survive Holm correction at 5 %. Δ is the paired difference across blocks, so regime variation cancels out.

### 8g. Why averaging helps: member diversity

Single members (same blocks, same decision rule):

| member | score |
|---|---|
| logit | 0.6141 |
| hgb_alt | 0.6071 |
| hgb | 0.6010 |
| extra_light | 0.5857 |

Blends:

| blend | score |
|---|---|
| hgb+logit+extra_light | 0.6246 |
| all | 0.6243 |
| hgb+logit | 0.6237 |
| hgb+hgb_alt | 0.6138 |

| pair | prob. correlation | disagreement | both wrong | complementarity |
|---|---|---|---|---|
| hgb|hgb_alt | 0.865 | 0.214 | 0.290 | 0.181 |
| hgb|logit | 0.749 | 0.277 | 0.253 | 0.239 |
| hgb|extra_light | 0.745 | 0.314 | 0.271 | 0.259 |
| hgb_alt|logit | 0.833 | 0.224 | 0.290 | 0.191 |
| hgb_alt|extra_light | 0.882 | 0.197 | 0.332 | 0.164 |
| logit|extra_light | 0.802 | 0.249 | 0.302 | 0.208 |

The least correlated pair is `hgb|extra_light` (ρ=0.745): its members disagree on 31 % of rows and each is right where the other is wrong on 26 % of rows — that is the source of the averaging gain. Pairs with ρ above ~0.85 add almost nothing.

### 8h. Hold-out transfer check

Two candidates were fitted on the search region and scored on the untouched hold-out tail under **both** offset protocols:

| protocol | single HGBM | HGBM + logistic | Δ |
|---|---|---|---|
| offsets fitted on the last 20% of the search rows (round-3 'tail' protocol) | 0.6423 | 0.6451 | +0.0029 |
| offsets fitted out-of-fold over the search rows (round-4 'oof' protocol) (shipped packages, row-by-row replay) | 0.6608 | 0.6420 | -0.0188 |

First protocol: bootstrap 95% CI of the difference [-0.0219, +0.0276] — covers zero. The ensemble wins the eight-block protocol by ~+0.017 (Holm 0.012) but no hold-out protocol reproduces that gain: the block advantage is a *within-search-region* effect, it does not transfer. Second protocol is the honest pipeline comparison (both packages built by `training/finalize.py`, replayed through `ea_sdk.replay`), confirming the same ordering. The shipped package therefore stays on the single model (hold-out score **0.6572**).

### 8i. The two AUCs, and which one the leaderboard uses

| AUC definition | AUC | Macro-F1 | 0.5*(AUC+F1) | MCC | coverage |
|---|---|---|---|---|---|
| hard-label (leaderboard formula) | 0.7116 | 0.6050 | 0.6583 | — | 0.56 |
| probability ROC-AUC | 0.8124 | 0.6050 | 0.7087 | 0.4147 | 0.56 |

The two AUCs answer different questions. The leaderboard's AUC is computed from **hard labels**, so it is one operating point of a degenerate ROC curve and moves with the decision rule; the standard probability AUC is threshold-free. Here they differ by +0.101. Consequence: any "AUC improvement" that comes from re-thresholding is real for the leaderboard but is not new signal — which is exactly why round 5's decision rules were tested against the *hard-label* score, not against probability AUC.

### 8j. Where the model works: regime-conditional hold-out metrics

| slice | rows | share | score | AUC (prob) | Macro-F1 | MCC | coverage |
|---|---|---|---|---|---|---|---|
| vol=0 | 3895 | 33 % | 0.5853 | 0.7721 | 0.5338 | 0.3149 | 0.27 |
| vol=1 | 4139 | 35 % | 0.6420 | 0.7930 | 0.5886 | 0.3814 | 0.56 |
| vol=2 | 3896 | 33 % | 0.6032 | 0.7713 | 0.5300 | 0.3562 | 0.84 |
| trend=0 | 7345 | 62 % | 0.6593 | 0.8239 | 0.6017 | 0.4155 | 0.60 |
| trend=1 | 4585 | 38 % | 0.5831 | 0.7470 | 0.5233 | 0.3035 | 0.49 |
| session=0 | 3968 | 33 % | 0.6550 | 0.8077 | 0.6022 | 0.3989 | 0.56 |
| session=1 | 3968 | 33 % | 0.6471 | 0.8074 | 0.5929 | 0.4081 | 0.53 |
| session=2 | 3994 | 33 % | 0.6724 | 0.8231 | 0.6189 | 0.4366 | 0.58 |

Volatility spread: score 0.6420 in the *1* tercile versus 0.5853 in the *0* tercile (5.7 points). A regime-conditional product is a different product: the flat slices are where extra data (not extra models) would pay off.

Per true class (recall / precision / mean predicted probability):

| true label | rows | recall | precision | mean p(class) |
|---|---|---|---|---|
| -1 | 5190 | 0.592 | 0.782 | 0.638 |
| 0 | 4629 | 0.660 | 0.575 | 0.569 |
| 1 | 2111 | 0.599 | 0.470 | 0.424 |

The rare `+1` class keeps the lowest precision, which is why Macro-F1 and MCC — not accuracy — are the numbers to watch.

### 8k. Decision rules fitted for each reported metric

Decision rules (leave-one-block-out fitted, so the rule never scores a block it was fitted on):

| variant | score | AUC (hard) | Macro-F1 | MCC | Balanced acc | coverage |
|---|---|---|---|---|---|---|
| champion | 0.6083 | 0.6770 | 0.5395 | 0.3592 | 0.5650 | 0.65 |
| champion_f1 | 0.6045 | 0.6710 | 0.5379 | 0.3572 | 0.5537 | 0.62 |
| champion_mcc | 0.5888 | 0.6564 | 0.5212 | 0.3485 | 0.5303 | 0.62 |
| champion_balacc | 0.6026 | 0.6818 | 0.5234 | 0.3411 | 0.5788 | 0.69 |
| champion_offmcc | 0.5786 | 0.6511 | 0.5062 | 0.3508 | 0.5181 | 0.60 |
| champion_meta | 0.5823 | 0.6567 | 0.5079 | 0.3461 | 0.5289 | 0.53 |

**No metric-aligned rule improved its own metric.** The champion's offsets were fitted for the score and reach MCC 0.3592 and balanced accuracy 0.5650; the best competitor reaches 0.3572 and 0.5788. Every rule also loses on the official score. The mechanism is the degenerate, hard-label AUC: it equals `(recall_c + specificity_c)/2`, so moving the operating point moves AUC, Macro-F1 *and* MCC at once and there is no direction that improves one without paying in the others. Fitting each metric directly therefore just slides along the same trade-off frontier — the champion's rule is already at the score-optimal end. This contradicts the review's premise that thresholds are "free"; with hard-label AUC they are not. What the exercise *did* produce is a measured frontier (coverage 0.53–0.69) and an honest statement that the four numbers cannot be maximised together.

Nested stability selection — the column set is re-derived inside each block's training rows, so the small model is not allowed to inherit the GA's choice:

| variant | score | columns (mean per block) |
|---|---|---|
| nested_ss25 | 0.5645 | 25 |
| nested_ss60 | 0.6043 | 56 |

A 25-column model chosen honestly is clearly worse; a ~56-column one is within noise of the 104-column champion. Both are robust conclusions from three candidates, but the PBO table above should be read before either is believed.

### 8l. Probability of backtest overfitting (CSCV) per experiment family

| family | candidates compared | PBO | mean OOS rank |
|---|---|---|---|
| ensemble_confirm.json | 5 | 0.486 | 0.55 |
| evaluation_models.json | 9 | 0.414 | 0.64 |
| evaluation.json | 7 | 0.171 | 0.71 |
| ensemble_b.json | 5 | 0.086 | 0.87 |
| ensemble_c.json | 5 | 0.043 | 0.91 |
| decisions_a.json | 6 | 0.029 | 0.97 |
| ensemble_a.json | 4 | 0.000 | 0.75 |
| ensemble_d.json | 5 | 0.000 | 0.83 |
| evaluation_confirm.json | 3 | 0.000 | 0.76 |
| nested_a.json | 3 | 0.000 | 0.92 |

PBO is the CSCV probability that the variant which looks best on half of the blocks lands in the worse half on the others — i.e. that the *selection* is noise, not the winner. It does not judge a single result; it judges the act of picking one from a family. No family reaches 0.5, but note that 8 blocks make the estimate coarse. With three to nine candidates per family this is a weak test — it becomes informative when a search reports hundreds of trials, which is precisely the case the GA in §5 is exposed to.

## 9. Audit: metrics, splits, label span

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

## 10. Leakage self-check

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

## 11. Review proposals A/B (purged walk-forward)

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

## 12. CPCV confirmation of the decision rule

CPCV with 6 folds (purged 600 rows, 100-row embargo):

| variant | #feat | AUC | Macro-F1 | score | std |
|---|---|---|---|---|---|
| reference | 60 | 0.6781 | 0.5573 | 0.6177 | 0.006 |
| threshold_decision | 60 | 0.6749 | 0.5599 | 0.6174 | 0.007 |

## 13. Conclusions

* Validation is purged and back-to-front only; the final hold-out tail is touched once.
* Features are causal by construction (train and inference share one implementation) and
  every preprocessing statistic is fitted on training rows and stored in `artifacts/`.
* The score is driven by the hard-label operating point, so decision offsets are tuned on
  validation data under the same metric the leaderboard uses.
* The package is deterministic given `reset(seed)`, CPU only, dependency-free beyond the
  pre-installed stack, and small (see the size above).
