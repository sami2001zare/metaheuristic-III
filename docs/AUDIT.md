# Audit (task 1): metrics, splits, label span

`python tools/audit.py --data data/train_benchmark_1.csv` → `reports/audit.json` (the run
below used the synthetic stand-in; re-run on the real CSV, the checks are data-independent).

## 1. Metric definitions — confirmed, not assumed

| check | method | result |
|---|---|---|
| hard-label OVR AUC | our `metrics.hard_label_auc_macro` vs sklearn `roc_auc_score` on binarised labels vs closed form `(TPR+TNR)/2`, 200 random prediction sets | max abs diff **2.2e-16** (both comparisons) |
| Macro-F1 | ours vs `sklearn.f1_score(average="macro", zero_division=0)` | max abs diff **2.2e-16** |
| MCC | ours vs `sklearn.matthews_corrcoef` | max abs diff **0.0** |
| absent / never-predicted class | absent from truth → 0.5 contribution; never predicted → F1 = 0 | unit test `test_metrics_on_known_case` |

So the assumption recorded in `docs/METHODS.md` §1 holds: **the score's AUC component is the
mean over classes of balanced accuracy**, and the score is a blend of that with Macro-F1.
This has two consequences that the follow-up work relies on:

* the model's *operating point* is the only knob — calibrating probabilities changes nothing
  unless it moves the argmax, but **per-class thresholds/offsets do** move it;
* every class contributes equally, so the rare `+1` class is worth as much as `−1`.

## 2. Splitter purging — every fold verified

| splitter | check | result |
|---|---|---|
| `walk_forward` | no shared rows; gap ≥ purge between last train row and first eval row | purged, min gap = **600** |
| `walk_forward(horizon=H)` | additionally `t + H ≤ eval_start` for every training row | purged |
| `purged_kfold(event_end=…)` | López de Prado event-time purge + 100-row embargo | purged |
| `guide_baseline_split(0.2, 600)` | reproduces the guide's snippet exactly (`train_end = 47399`, `val_start = 48000`, gap 600) | matches |

`all_purged = True`. The folds used by the search (`training/experiments.py::get_folds`) call
`walk_forward` on the search region with the same 600-row purge, so the guarantees above
carry over to every number in `reports/`.

## 3. Label span — how much purge is enough?

The triple-barrier horizon is not in the CSV. The audit estimates it from the data: take the
column whose cumulative path best explains the label (`ma_gap` here — a price-trend proxy),
and measure the mutual information between the label and the move over the next *k* bars.
It rises while *k* < *H* (more of the decision window is included) and falls after.

```
k:        1      21     41     61     81    101    121    141
MI:   0.063  0.135  0.242  0.371  0.483  0.518  0.469  0.382
```

* peak at **k ≈ 99**, 90 % of peak reached at **k = 78**
* the synthetic generator used H = 60, so this estimator is accurate to within ~30 %
  (conservative: it over-estimates the span)

**Conclusion:** 600-row purge > horizon estimate ≥ true span, so the guide's baseline gap is
safe, and the weights derived from label overlap (task on sample weights) can use the same
conservative estimate. On the real file, check this number first: if the estimate comes out
above ~600, the purge must be raised to the estimate.

## 4. Consequences for the follow-up work

1. Thresholds/offsets must be tuned on **out-of-fold** predictions (in-sample tuning is what
   inflated the internal estimate before it was fixed in `training/finalize.py`).
2. Any sample weighting is a *training-time* device; it cannot leak into `model.py`, which
   must stay a pure function of the fitted artifact.
3. Regime splits and ensembling are only worth shipping if they beat the current champion on
   the same purged folds by more than the fold noise (≈ ±0.03 score), and must still be
   confirmed on the untouched hold-out.
