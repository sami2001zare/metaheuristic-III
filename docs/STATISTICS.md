# Statistical evaluation (round 3)

The previous round could only say "inside fold noise" because 3 folds give a standard error
of roughly ±0.03 on a score that is itself ~0.61. This round replaces point estimates with
**paired comparisons over 8 purged blocks**, a bootstrap interval, and a multiple-comparison
correction. Everything lives in `training/evaluate.py` (+ `training/variants.py`); results in
`reports/evaluation.json` and `reports/evaluation_models.json`.

## Design

**Block layout.** The search region (first 80 % of rows) is cut into 8 contiguous evaluation
blocks of 4 500 rows each. Each block is evaluated by a model trained on *all* rows before
`block_start − purge`. Blocks are mutually disjoint and every one of them is separated from
its training data by the purge gap, so the block scores are 8 independent draws from the
*same* protocol the grader uses (288-row warm-up dropped from scoring).

**Paired comparisons.** Every variant runs on exactly the same 8 blocks. Differences are
therefore paired, which removes the block-to-block regime variation from the comparison —
the dominant source of noise. For each variant we report

* per-block scores and their mean ± std,
* Δ = mean(variant) − mean(reference),
* a 95 % **paired bootstrap** CI of Δ (2 000 resamples of the 8 block differences),
* a paired **t-test** (n = 8) and, where n ≥ 6, a **Wilcoxon** signed-rank test,
* the **win rate** (share of blocks where the variant beats the reference),
* **Holm**-corrected p-values over the family of comparisons in the run.

**Decision rules are never tuned on their own scores.** Each variant's probabilities are
fitted once per block, then the decision rule (offsets, per-class thresholds, meta-labeling
filter, overall threshold) is fitted on the *other seven blocks* and applied to the held-out
block (leave-one-block-out). This removes the in-sample inflation that a naive threshold
search would introduce.

**Cost control.** Training rows are subsampled with `--stride 3` during the sweep (a
deterministic every-third-row sample, ~9 600 rows per fit) to make ~20 variants affordable;
the reference and every serious candidate are then re-run at full resolution.

## Purge / embargo sensitivity

The review's leakage probe: run the reference variant with purge ∈ {78, 234, 600, 1200} rows
(1×, 3×, 7.7×, 15× the estimated 78-bar label span), keeping the evaluation blocks fixed and
moving only the training cut. **If a smaller purge inflated the score, there is leakage;
if scores are flat, the purge is doing its job and the guide's 600 rows are conservative
rather than necessary.** Results are in `reports/evaluation_models.json → purge_sensitivity`.

## What is *not* claimed

* 8 blocks of one dataset is 8 samples. A p-value of 0.05 here is suggestive, not proof.
* The synthetic stand-in has a strong, persistent latent drift, so *absolute* scores are
  not transferable; the **ranking of variants** is what the harness is for, and the ranking
  is re-derived on the real file with the same command.
* Subsample stride 3 changes the training set size; comparisons between variants are
  internally consistent (same stride), comparisons against round-2 numbers are not exact.
