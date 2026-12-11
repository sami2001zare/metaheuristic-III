# Round 4 — Ensembles, diversity and the transfer test

_Everything below is reproducible with the commands in §7. Machine-readable evidence lives in
`reports/ensemble_{a,b,c,d}.json`, `reports/ensemble_confirm.json`,
`reports/ensemble_diversity.json`, `reports/holdout_paired.json`; the rendered tables appear in
`reports/final_report.md` §8f–8h._

## 1. Question

Round 3 ended with a shipped single model (HistGradientBoosting, 104 features, GA-tuned
parameters, offset decision rule, hold-out **0.6572**). Gradients boosting with different
inductive biases should be additive: a histogram GBDT (HGBM) and a multinomial logistic
regression (logit) disagree on ~28 % of rows and are only ρ≈0.75 correlated (§5), so an
equal-weight average is a cheap variance reduction that costs nothing at inference beyond a
second `predict_proba`.

Three questions were asked, in order:

1. Does an ensemble beat the single model **on the eight purged evaluation blocks**?
2. Which combination and which weighting rule (equal / OOF-tuned / stacked)?
3. Does any gain **survive outside the search region**, i.e. on the untouched hold-out tail?

The answer is: yes, yes, (equal weights, HGBM+logit), **no**. The package stays on the single
model, and this document is the record of why.

## 2. Protocol

Identical to round 3 (`docs/STATISTICS.md`):

* 8 contiguous blocks inside the search region (rows `0 … 48 000`), each with an expanding
  training set and a **600-row purge** before the evaluation block;
* the last 12 000 rows are the hold-out and are never used for any choice in this round;
* decision offsets are fitted **leave-one-block-out** (the offsets used on a block come from
  the other seven blocks), so no block sees its own labels;
* paired Δ across the 8 blocks, bootstrap 95 % CI, paired t-test, Wilcoxon, **Holm** correction
  over the family of comparisons in each batch;
* `--stride 4` for candidate screening (every 4th training row, ~4× faster), then `--stride 1`
  for the survivors.

**Leakage discipline for the parts that learn.** Weight tuning and stacking need out-of-fold
predictions. They are produced *inside the training rows of each outer block*: the block's
training rows are split into four consecutive inner folds, each fold is predicted by the
members fitted on the other three, and the weights/meta-model learn from those predictions.
The evaluation block is never part of any fitting step — the nested protocol is implemented in
`training/evaluate.py::_inner_oof` / `fit_ensemble_on_block` and `training/ensembles.py`.

## 3. What was tried

All members use the champion's 104 columns, so each comparison isolates the *modelling* change.

| batch | candidates | stride | outcome |
|---|---|---|---|
| **A** — plumbing check | HGBM+LightGBM (equal and OOF-weighted), HGBM+HGBM-seed control | 4 | control reproduces the champion **bit-for-bit** (HGBM is deterministic, so a second seed is not diversity); LightGBM pair +0.0047, Holm null |
| **B** — sklearn-only | HGBM+shallow-HGBM, HGBM+ExtraTrees, three-way, HGBM+logit+ExtraTrees | 4 | HGBM+logit+ExtraTrees +0.0128, best of the batch |
| **C** — stacking | stacking on inner OOF, OOF-weighted two-model | 4 | **stacking loses** (−0.0009); OOF weights reproduce equal weights (+0.0072) |
| **D** — budget-safe | HGBM+logit, HGBM+logit+small-ExtraTrees, HGBM+small-ExtraTrees, HGBM+alt-HGBM+logit | 4 | **HGBM+logit +0.0160** with a 1.4 MB artifact |
| **confirm** | the four survivors at full resolution | 1 | all four survive Holm |

### Artifact-budget check (why ExtraTrees was dropped)

Fitted on 48 000 rows, 104 features (`training/finalize.py` members, compressed joblib):

| member | fit time | artifact | per-row inference |
|---|---|---|---|
| HGBM (champion) | 26.9 s | 1.35 MB | 3.97 ms |
| multinomial logit | 2.1 s | **0.01 MB** | **1.23 ms** |
| ExtraTrees (default) | 18.0 s | **42.40 MB** | **57.77 ms** |

ExtraTrees is 30 % of the size budget for a member that is *worse on its own* (0.5857 vs
0.6010 for HGBM, §5) and 15× slower per row. It was replaced by a shrunken variant
(`extra_light`: 120 trees, depth 11, 25 samples/leaf) and then dropped: the HGBM+logit pair
scored as well or better at 1 % of the size. The shipped budget (200 MB, 20 min, CPU) was never
at risk; the decisive constraint was that the two-model package triples the artifact size for a
gain we could not confirm (§6).

## 4. Block results

Screening, stride 4, reference = champion (0.6074 ± 0.035):

| variant | score | Δ | 95 % CI | p (t) | Holm |
|---|---|---|---|---|---|
| ens_logit_hgb_alt (HGBM + shallow HGBM + logit) | 0.6248 | +0.0174 | [+0.005, +0.028] | 0.036 | 0.108 |
| ens_logit_hgb (HGBM + logit) | 0.6234 | +0.0160 | [+0.007, +0.024] | 0.016 | 0.064 |
| ens_logit_hgb_light (+ shrunken ExtraTrees) | 0.6149 | +0.0075 | [−0.002, +0.016] | 0.192 | 0.383 |
| ens_hgb_light (HGBM + shrunken ExtraTrees) | 0.6099 | +0.0024 | [−0.005, +0.010] | 0.603 | 0.603 |
| ens_stack_hgb_alt (stacking) | 0.6066 | −0.0009 | [−0.011, +0.010] | 0.890 | 0.890 |

Confirmation, **stride 1** (no row subsampling), reference = champion (0.6093 ± 0.038):

| variant | score | Δ | 95 % CI | p (t) | Holm | win rate |
|---|---|---|---|---|---|---|
| ens_logit_hgb_w (OOF-tuned weights) | 0.6290 | +0.0197 | [+0.011, +0.028] | 0.005 | 0.015 | 1.00 |
| ens_logit_hgb_alt_w | 0.6290 | +0.0196 | [+0.009, +0.030] | 0.010 | 0.016 | 0.88 |
| ens_logit_hgb_alt | 0.6273 | +0.0180 | [+0.008, +0.028] | 0.016 | 0.016 | 0.75 |
| **ens_logit_hgb** | **0.6266** | **+0.0173** | **[+0.010, +0.024]** | **0.003** | **0.011** | **0.88** |

All four clear Holm at 5 %. The OOF-weighted version is nominally 0.002 better but needs an
inner 4-fold fit per block (478 s vs 140 s) and its learned weights averaged 0.33/0.68 — i.e.
it rediscovered "mostly HGBM". **Equal weights were chosen**: same effect, no extra machinery,
no extra artefact.

## 5. Why averaging helps — and where it stops helping

`training/diagnose_ensemble.py` (4 blocks, stride 4, 2000-row bootstrap not needed here):

| member | score alone |
|---|---|
| logit | 0.6141 |
| hgb_alt (shallow HGBM) | 0.6071 |
| hgb (champion) | 0.6010 |
| extra_light | 0.5857 |

| pair | ρ (probability corr.) | disagreement | both wrong | complementarity |
|---|---|---|---|---|
| **hgb \| logit** | **0.749** | **0.277** | **0.253** | **0.239** |
| hgb \| extra_light | 0.745 | 0.314 | 0.271 | 0.259 |
| logit \| extra_light | 0.802 | 0.249 | 0.302 | 0.208 |
| hgb_alt \| logit | 0.833 | 0.224 | 0.290 | 0.191 |
| hgb \| hgb_alt | 0.865 | 0.214 | 0.290 | 0.181 |
| hgb_alt \| extra_light | 0.882 | 0.197 | 0.332 | 0.164 |

Two lessons that generalise beyond this dataset:

* **Diversity, not individual strength, drives the gain.** `logit` is the best single member on
  these blocks yet it is the *weakest* member when the blend is already HGBM-based: adding it
  to HGBM helps (ρ 0.749), whereas the correlated second HGBM (ρ 0.865) adds nothing.
* **More members is not more.** `all` (0.6243) and `hgb+logit+extra_light` (0.6246) are
  indistinguishable from `hgb+logit` (0.6237) while carrying 42 MB and 58 ms/row. Diminishing
  returns start at ρ ≈ 0.85.

Stacking was expected to be the strongest combiner and was the weakest (−0.0009): three class
probabilities per member over ~10 000 inner-OOF rows is a noisy 9-feature meta-problem, and the
meta-model ends up re-learning the prior rather than the blend. Reported as a negative result.

## 6. The transfer test — the reason nothing was shipped

The eight blocks live **inside the search region**, and every round of this project has chosen
its features there. That is exactly the situation in which a small, real-looking gain can be an
artefact of having selected on the same rows. The untouched hold-out tail is the referee:

| protocol | single HGBM | HGBM + logit | Δ |
|---|---|---|---|
| offsets on the last 20 % of search rows (tail) | 0.6423 | 0.6451 | +0.0029 |
| offsets out-of-fold on search rows (OOF) | **0.6608** | 0.6420 | −0.0188 |

* The tail protocol (bootstrap CI of Δ `[−0.022, +0.028]`) is a coin flip.
* The OOF protocol — the honest one, since every search row then gets a prediction from a model
  that never saw it — puts the single model **1.9 points ahead**.

Both directions say the same thing: **the +0.017 measured on eight blocks does not transfer**.
Hence `training/finalize.py` defaults to the single model (and raises if you ask for the tail
protocol with several members), and `reports/champion_columns.json` is unchanged.

### A side finding worth keeping: the offset protocol matters more than the ensemble

While building both packages the offset-fitting protocol was changed from "fit on the last
20 % of the search rows using a model trained on the first 80 %, then refit on 100 %" to
"4-fold out-of-fold over the search rows" (`fit_final_oof`). The mismatch costs the single
model real accuracy on the hold-out:

| single HGBM, shipped package | hold-out score | AUC | Macro-F1 |
|---|---|---|---|
| tail offsets (round 3, **still shipped**) | 0.6572 | 0.7101 | 0.6043 |
| OOF offsets | 0.6608 | 0.7086 | 0.6130 |

The gain sits in Macro-F1, but AUC moves the other way and the difference is inside the ±0.02
block noise. It is documented, reproducible (`training/finalize.py --offsets oof`), and **not
adopted**: a protocol change that cannot be separated from noise is not worth re-validating
the whole package for, and the tail protocol has the advantage of never fitting anything on
the rows adjacent to the hold-out.

## 7. Reproduce

```bash
# candidate screening (each batch ~20 min on 2 cores)
python training/evaluate.py --blocks 8 --stride 4 --variants champion,ens_logit_hgb \
    --n-boot 800 --out reports/ensemble_d.json
# full-resolution confirmation of the survivors
python training/evaluate.py --blocks 8 --stride 1 \
    --variants champion,ens_logit_hgb,ens_logit_hgb_w --out reports/ensemble_confirm.json
# member diversity
python training/diagnose_ensemble.py --blocks 4 --stride 4
# alternative offset protocol / ensemble packages (not shipped)
python training/finalize.py --offsets oof --members hgb,logit
```

## 8. Decision log

| candidate | verdict | reason |
|---|---|---|
| HGBM + logit, equal weights | **block winner, not shipped** | +0.0173 on blocks (Holm 0.011) but +0.003 / −0.019 on the hold-out; costs 2× artifact size and 2× inference |
| HGBM + logit, OOF weights | rejected | same score as equal weights, 3.4× runtime, learned weights ≈ 1/3–2/3 |
| stacking (logistic meta) | rejected | −0.0009 vs champion on blocks |
| ExtraTrees members | rejected | 42 MB, 58 ms/row, worst single member |
| LightGBM members | rejected (offline only) | not pre-installed; cannot ship |
| two HGBM seeds (control) | — | identical to the champion, confirms the harness is deterministic |
| OOF offset protocol | documented, not adopted | +0.004 hold-out, cannot be separated from noise |

## 9. What would make an ensemble worth shipping

1. **A larger search region.** The block advantage is ~1.5 σ of the block spread; with more
   folds of *fresh* data a 1.7-point effect would be separable.
2. **A genuinely different model class** with ρ ≈ 0.6 to HGBM (a sequence model, or a
   distance/kernel model on the price path) rather than another tree ensemble.
3. **Cheaper combination at the same size** — e.g. distilling the blend into a single HGBM
   (train on the blend's soft labels) trades inference cost for nothing but keeps the accuracy
   if the effect is real. Worth trying only after (1).
