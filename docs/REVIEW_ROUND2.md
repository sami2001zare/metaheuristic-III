# Review round 2: what was proposed, what was tested, what shipped

The review proposed eight ranked changes. Every one was implemented behind a switch and
measured on the **same purged walk-forward folds** (and the decision-rule change was
re-measured on **CPCV**). Nothing touches the hold-out tail except the single final replay.
Scripts: `tools/audit.py`, `tools/leakage_check.py`, `training/ablation_review.py`,
`tools/weights.py`. Raw numbers: `reports/ablation_review.json`, `reports/cpcv_confirm.json`.

## 1. Audit of metrics and CV — done, and it changed nothing (good)

* hard-label OVR AUC ≡ mean per-class `(TPR+TNR)/2` ≡ balanced accuracy: verified against
  `sklearn.roc_auc_score` and the closed form, **max abs diff 2.2e-16** over 200 random
  cases. Macro-F1 and MCC match sklearn exactly.
* all four splitters verified purged, including the guide's exact 80/20 + 600-row gap
  (`train_end=47399`, `val_start=48000`).
* label span estimated from the data: MI peaks at k≈99, 90 % of peak at **78 bars**, so the
  600-row purge is ~7.7× the label window. Safe.

**One real problem was found and fixed, though not in the metrics:** the GA's genome is a
*positional* boolean mask, and adding features reordered it. Persisting a champion by mask
silently re-selected a *different* feature set. Champions are now persisted by **column
name** (`reports/champion_columns.json`, `training/champion.py`), and old masks are converted
by name with the family rules that were in force when they were produced.

## 2. Threshold / decision optimisation — a tie, so not adopted

| variant | walk-forward score | CPCV score |
|---|---|---|
| argmax + log-prior offsets (current) | 0.6137 | 0.6177 |
| sigmoid calibration + per-class thresholds `p_c > T_c` | 0.6147 | 0.6174 |
| sigmoid calibration only | 0.6137 | — |

Calibration alone is **provably** a no-op on the score: a monotone map per class cannot
change an `argmax`. The threshold rule does move the operating point, and it moves it in the
right direction on walk-forward (+0.001) but not on CPCV (−0.0003). Both deltas are far
inside the fold spread (±0.005–0.05). The threshold variant is implemented
(`core.binary_offset_decision`, `core.fit_thresholds`, `--adopt` with a 0.01 margin) and
**not** adopted. This is the expected outcome given §1 of the methods doc: with hard labels
there is one operating point, and the offset rule already tunes it.

## 3. Class weights / López de Prado sample weights — hurt, not adopted

Weights = uniqueness × |return attribution| × time decay, normalised to mean 1, computed per
fold from that fold's training rows only (`training/weights.py`).

| | score |
|---|---|
| no weights | **0.6137** |
| weights only | 0.6059 |
| weights + threshold | 0.6050 |

Why it hurts: uniqueness is essentially **constant** at this label density (78-bar labels on
every bar → every bar covered by ~78 labels → uniqueness ≈ 1/78 for all rows, so it only
rescales). What remains is attribution, which up-weights rows with large moves — but on this
data the label already *is* a large-move detector (`corr(label, future move) = +0.74`), so
re-weighting mostly amplifies a signal the loss already sees, at the cost of variance.

## 4. Feature engineering: volatility-normalised / ATR-style / regime — redundant here

Implemented in the shipped `model.py` (so they are available at inference): per input
`x/σ20` ("move / ATR"), `mom/σ20`, `σ20/σ100`, plus market-level `vol__level`,
`vol__z250`, `vol__trend` and `regime__highvol/lowvol/volratio/trend/absret`. 223 causal
features in total, same causality tests pass.

| test | score |
|---|---|
| original 60 champion columns | **0.6137** |
| + new families, same model | 0.6137 (unused) |
| new families **only** (44 columns) | 0.5485 |

The new family is not useless (0.55 alone beats the 0.36 constant baseline), but it is
**redundant**: `voln` is `mom / σ` and `mom` is already selected for 4 inputs, with median
|r| = 0.64 and 25 % of the new columns above |r| = 0.8 against an existing champion column.
There are no raw OHLCV columns in this schema, so a true ATR / range-over-ATR / relative
volume cannot be computed — the inputs are already returns and z-scores.

**Decision:** kept in the library (they cost nothing at inference and are candidates the GA
can pick if the real data differs), but the shipped champion keeps its original 60 columns.

## 5. Regime conditioning — no gain

Two models (high-vol / low-vol via `regime__highvol`), routed per row: **0.6048** vs 0.6137.
Splitting halves the data per model; the interaction is already available to the trees
through the regime features. Not adopted.

## 6. Ensembling — not pursued

Not implemented as a shipped change: the A/B results above show every single-family
modification landing inside the fold noise, and a blend of models that all score within
±0.01 is unlikely to clear the noise bar. It remains the most promising *next* step (see
`docs/REFLECTION.md`), to be judged with CPCV and a paired test rather than a point estimate.

## 7. Model / algorithm benchmarks — already covered

The zoo (logit / RF / ExtraTrees / HistGB) is benchmarked in `reports/final_report.md` §2 on
identical folds; the search space already mixes model family with hyper-parameters. Nothing
new shipped.

## 8. Search improvements — partially adopted

* NSGA-II already runs with a fixed seed and a matched-budget random-search control.
* **New:** the feature-selection artifact is now name-based (see §1), so a champion survives
  the feature library evolving — this was a genuine bug found by the review.
* Fold-variance as a third objective: **deliberately not added**. With 3 folds the variance
  estimate is far noisier than the effect it would select on, and it would have pushed the
  search toward degenerate solutions. Reported instead as `score std` next to every result.
* Threshold as a genome gene: rejected because its effect is a tie (§2) and it would double
  the evaluation cost for a parameter that cannot help under our metrics.

## Net effect on the shipped package

| | before review | after review |
|---|---|---|
| features | 167 | 223 available, champion still uses its 60 |
| preprocessing | `SimpleImputer` (median) | same |
| decision rule | argmax + tuned log-prior offsets | same (threshold rule measured, not better) |
| weights | none | available, measured, not better |
| hold-out score | 0.6418 | **0.6400** |
| package size | 1.33 MB | 1.33 MB |
| inference | 5.3 ms/row | 5.3 ms/row |

The honest summary: the review's *infrastructure* items (audit, leakage check, CPCV, sample
weights, threshold rule, regime split, new feature families) are all implemented, measured
and documented — and on this data none of them beats the simpler champion. The one real
defect the review surfaced was the positional-mask fragility, which is now fixed and would
have been a silent, serious bug on the real dataset.

Those same tools are exactly what the real CSV needs: run `tools/audit.py` first (if the
label span comes out above 600, raise the purge), then `tools/leakage_check.py`, then the
A/B script with `--adopt` to let a variant displace the champion only if it clears the
margin.
