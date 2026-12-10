# Round 3: statistical power, leakage probes, and one change that survived

Round 2 ended with "all deltas are inside fold noise". This round builds an evaluation
harness that can actually *resolve* deltas, re-runs every proposal through it, and — for the
first time — ships a change that clears a corrected significance threshold.

Scripts: `training/evaluate.py` (harness + variants), `training/variants.py` (registry),
`training/tune_hgb.py` (decoupled hyper-parameter search), `docs/STATISTICS.md` (method).
Data: `reports/evaluation*.json`, `reports/hgb_tuning*.json`.

## 1. The harness (what changed scientifically)

| round 2 | round 3 |
|---|---|
| 3 walk-forward folds | **8 non-overlapping purged blocks** |
| point estimate + std | paired Δ, **bootstrap CI**, paired t-test, Wilcoxon |
| no multiplicity control | **Holm correction** over each family of comparisons |
| decision rules tuned on their own scores | **leave-one-block-out** tuning of every decision rule |
| purge = 600 assumed | **purge/embargo swept over 78 → 1200** |
| 9 variants | 20 variants in three runs, then the winner re-run at full resolution |

Reference score and its own uncertainty: **0.6058, bootstrap 95 % CI [0.581, 0.628]** — i.e.
the block-to-block spread is ±0.04, which is why nothing small was resolvable in round 2.

## 2. Everything that did not survive (and is therefore not shipped)

| variant | Δ vs champion | 95 % CI | Holm | verdict |
|---|---|---|---|---|
| explicit `class_weight='balanced'` | +0.0000 | [0, 0] | — | identical to built-in weighting |
| meta-labeling filter | −0.0035 | [−0.009, +0.001] | 0.45 | no |
| per-class thresholds | −0.0042 | [−0.009, 0.000] | 0.45 | no (and it lost on CPCV too) |
| downsample class 0 | −0.0066 | [−0.013, −0.001] | 0.45 | no |
| López de Prado sample weights | −0.0079 | [−0.016, −0.000] | 0.45 | no |
| no class weighting | −0.0080 | [−0.019, +0.000] | 0.45 | confirms weighting *helps* |
| HGB early stopping on fold tail | −0.0021 | [−0.010, +0.007] | 1.0 | no |
| stronger L2 / shallower trees | −0.0057 | [−0.017, +0.005] | 1.0 | no |
| deeper trees / no L2 | −0.0068 | [−0.019, +0.004] | 1.0 | no |
| logistic regression on all features | −0.0011 | [−0.017, +0.014] | 1.0 | no — but *equal*, which says the 3-class signal is nearly linear here |
| collinearity-pruned (52 cols) | −0.0028 | [−0.013, +0.006] | 1.0 | no |
| **30 most importance-stable cols** | **−0.0431** | [−0.053, −0.033] | **0.0007** | **significantly worse** |

The last line is the useful negative result: aggressive parsimony *costs* 0.043 score, so
the 60-column champion is already near the accuracy/parsimony frontier, and my round-2
worries about needing fewer features were unfounded.

## 3. The leakage probe (purge / embargo sweep)

Same 8 evaluation blocks, only the training cut moves:

| purge | score | Δ vs 600 | p | mean training rows |
|---|---|---|---|---|
| 78 (1× horizon) | 0.6087 | +0.0055 | 0.42 | 27 672 |
| 234 (3×) | 0.6061 | +0.0029 | 0.68 | 27 516 |
| **600 (guide)** | 0.6058 | — | — | 27 150 |
| 1200 (15×) | 0.5982 | −0.0051 | 0.28 | 26 550 |

The trend from 1200 → 78 is +0.010 overall, i.e. ~+0.0006 per 100 rows of retained data —
the signature of *more training data*, not of leakage (a leaky setup jumps sharply as the
gap closes). At 78 rows the gain is +0.005 with p = 0.42. **Conclusion: 600 is conservative
and safe; no evidence of leakage at 1× the horizon, but no reason to shrink it either.**
Embargo (`--embargo`) is implemented and can be layered on the same way.

## 4. What did survive: the volatility/regime feature families

Round 2's A/B said the new families were "redundant" — but that test compared the *wrong
thing* (new-only vs old-only, conflating a 44-column model with a 60-column one). With the
proper paired design at full resolution:

| variant | cols | score | Δ vs champion | 95 % CI | p (t) | Holm | win rate |
|---|---|---|---|---|---|---|---|
| champion (60) | 60 | 0.5989 | — | — | — | — | — |
| + volatility/regime (104) | 104 | **0.6093** | **+0.0104** | [+0.006, +0.015] | **0.004** | **0.009** | **1.00** |
| + families & retuned HGB | 104 | **0.6110** | **+0.0121** | [+0.004, +0.021] | 0.037 | 0.037 | 0.75 |

The families win on **all 8 blocks** and survive Holm correction — the only change in three
rounds to do so. **Adopted** (`reports/champion_columns.json`, 104 columns).

The retuned HGB (`lr=0.06, 31 leaves, min_leaf=20, L2=0`, chosen from a 24-point grid run
*outside* the GA) is nominally slightly better but less stable (75 % win rate, wider CI), so
it was **not** adopted. The decoupled search itself is kept as a tool: it found in 24 fits
that learning rate dominates (0.03–0.06 ≫ 0.10 ≫ 0.20) and that capacity/regularisation
barely matter — a cleaner statement than the GA's mixed genome could make.

## 5. Effect on the shipped package

| | round 2 | round 3 |
|---|---|---|
| features | 60 | **104** (+ volatility-normalised, vol-regime, regime flags) |
| model | HGB, GA-tuned | same |
| decision rule | offsets, argmax | same |
| **hold-out score** | 0.6400 | **0.6572** |
| hold-out AUC / F1 / MCC | 0.691 / 0.589 / 0.409 | **0.710 / 0.604 / 0.413** |
| package size | 1.33 MB | 1.37 MB |
| inference | 5.3 ms/row | 5.3 ms/row |

The hold-out gain (+0.017) is larger than the block-level estimate (+0.010), which is a
pleasant surprise rather than a claim — the hold-out was untouched by all of this and is
evidence that the block-based ranking transfers.

## 6. Honest limits of round 3

* 8 blocks is 8 samples; Holm-corrected p = 0.009 is strong evidence *for this dataset*, not
  a guarantee. The synthetic series has a persistent latent drift that makes it far more
  predictable than real intraday data, so absolute scores will drop sharply on the real file.
* The environment is 2 vCPUs. Full-resolution runs (stride 1) cost ~4 s per fit, so the
  sweep is a compromise: 20 variants × 8 blocks at stride 3 plus a 3-variant full-resolution
  confirmation. Any *future* comparison should be confirmed at stride 1 the same way.
* No real prices are in this schema, so true ATR / range-over-ATR / relative volume cannot
  be computed. The volatility normalisation used here (`x / σ20`, `σ20 / σ100`) is the
  closest causal analogue and it is what the significance test rewards.
* Meta-labeling, ordinal models and monotonic constraints remain untested (monotonic
  constraints need a signed domain hypothesis per feature; with 104 features that is not
  credible).
