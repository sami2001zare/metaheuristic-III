# Reflection: what worked, what did not, what we would do next

## What worked

* **Sharing one feature implementation between training and inference.** `model.py` is
  imported by the training code, so "train/inference parity" is enforced by construction
  and covered by a test rather than by discipline. The same applies to the causality test:
  appending future rows cannot change a feature row that was already emitted.
* **Tuning the operating point on the official objective.** Because the AUC component is
  computed on hard labels, the decision offsets are as important as the classifier itself.
  On the imbalance ablation, balanced weights alone lifted AUC from 0.6516 to 0.6857;
  adding the offset search lifted Macro-F1 from 0.5044 to 0.5282 and the combined score to
  its best value. That is a bigger, cheaper win than any hyper-parameter change.
* **Purged walk-forward folds.** Fold scores vary by ±0.03–0.06, which is the same order as
  the differences between most model families — i.e. a single 80/20 split would have been
  useless for model selection.
* **The EA's parsimony objective.** Without it the search kept 140–167 features for equal
  accuracy. With it, the champion uses 60 features, which also cut the shipped artifact to
  1.3 MB and inference to ~5 ms/row.

## What did not work / what surprised us

* **Boosted trees were not automatically best.** On this data (12 inputs, ~167 engineered
  features) plain L2 logistic regression on standardised relative features beat RandomForest
  and untuned HistGradientBoosting. Only after the search tuned HistGB (long learning rate,
  large `min_leaf`, heavy subsampling) did it become the best single model — by about
  +0.026 score over the logistic reference at full strength.
* **RandomForest is too expensive to search over.** It consumed 35–80 s per fitness
  evaluation versus 1–13 s for ExtraTrees at the same feature count, for no accuracy gain,
  so it was dropped from the search zoo (still benchmarked).
* **Evolution vs random search is closer than the literature suggests.** At 126 fits each,
  the GA's best *penalised* fitness was clearly higher (+0.024), but at full strength the
  re-scored margin was +0.003 — well inside the fold noise. The durable advantage was
  efficiency (same score, 2.3× fewer features), not raw accuracy. Reporting only the proxy
  numbers would have overstated the result.
* **An ensemble can win the validation protocol and still be wrong.** Round 4's
  HGBM + logistic blend beat the single model by +0.017 on all eight purged blocks
  (Holm 0.012, 7/8 wins) — and then failed to reproduce the gain on the untouched hold-out
  (+0.003 with one offset protocol, −0.019 with the other). The blocks all live inside the
  search region the features were chosen in; a 1.5 σ effect there is not evidence about
  anywhere else. It was rejected, and the rejection is the most useful result of the round
  (`docs/ROUND4.md`).
* **Diversity beats individual strength, but only up to ρ ≈ 0.85.** The logistic member is
  the strongest single model on the blocks and helps the blend (ρ 0.749 to HGBM); a second
  HGBM (ρ 0.865) and ExtraTrees (0.745 but much weaker) add nothing or little for 30 % of the
  size budget. Stacking on inner-OOF probabilities was *worse* than equal weights.
* **Threshold-dependent metrics are not free knobs.** Round 5 fitted decision rules for MCC,
  Macro-F1 and balanced accuracy (offsets and per-class thresholds, all leave-one-block-out)
  and *none* improved its own target. The reason is that the leaderboard's AUC is computed from
  hard labels, so it equals `(recall+ specificity)/2` per class: AUC, F1 and MCC all move with the
  same threshold. The champion's score-fitted offsets already sit at the score-optimal end of
  that single frontier. Balanced accuracy *can* be bought — for 0.6 points of score.
* **Meta-labeling did not pay here.** A secondary correctness model that filters to 53 %
  coverage cost 2.6 points, because the filter learns to say "flat" and class 0 is the weakest
  class in the macro average.
* **Small capacity loses more than expected.** A column set re-derived inside each block's
  training rows (no GA leak) needs ~56 columns to match the 104-column champion; 25 columns
  costs 4.4 points. The GA's parsimony objective stopped at roughly the right place.
* **The rare class stays hard.** `+1` has 13 % of rows; even the final model reaches only
  0.40 recall on it. Every +0.01 F1 there is worth +0.003 total score.

## With more time / compute

1. **Adapt the barriers' asymmetry.** The class imbalance is an artefact of the labelling
   (symmetric barriers on a drifting process). A model that models the hitting-time
   distribution (e.g. a survival/hazard model over the next H bars) instead of a flat
   three-way classifier should recover a lot of `+1` recall — that is where the score is.
2. **More folds, multiple seeds.** Fold variance is currently comparable to model
   differences; 5 folds × 3 seeds with a paired test would make selection defensible.
   Cheaper alternative: keep 3 folds but average fitness over 2 seeds.
3. **Distil the ensemble into one model.** If the blend's advantage is real, training a single
   HGBM on the blend's soft labels should keep most of it at 1× inference cost — a cheaper
   path to the same accuracy than shipping two artifacts.
4. **Better search budget allocation.** Successive halving (small row subsample → full rows
   only for survivors) would roughly triple the number of genomes evaluated for the same
   wall time; the current proxy-evaluate-then-recheck pipeline is a hand-rolled version of it.
4. **Model stacking / calibration.** A logistic blend of the HGB, ExtraTrees and logistic
   probability vectors, calibrated with `CalibratedClassifierCV`, is the obvious next step
   given how different their error patterns are.
5. **Incremental features instead of recomputation.** `update()` recomputes 250-row windows
   for every bar (5 ms). Caching rolling statistics in model state would cut this by ~50×,
   which matters only if the hidden test set is much larger than assumed.
6. **Inspect per-fold failures.** Fold 0 of the walk-forward replay scores 0.634 vs 0.591
   for fold 1; characterising the regime difference (and adding a regime-conditional model
   switch) is likely worth more than further hyper-parameter tuning.
