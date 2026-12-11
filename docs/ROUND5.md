# Round 5 — The binding constraint is the data, and what can still be done honestly around it

_The review's first point is the right one and it reshapes this round: every number in this
repository was produced on a synthetic stand-in. What follows is (a) what that invalidates,
(b) the three changes that were still worth testing on the stand-in and what they showed,
(c) the tooling that makes the real-data run a single command instead of a project._

Evidence: `reports/decisions_a.json`, `reports/nested_a.json`, `reports/pbo_audit.json`,
`reports/regime_report.json`, `reports/schema_check.json`; rendered in
`reports/final_report.md` §8i–§8l.

## 1. What the stand-in invalidates — and what it does not

| question | answerable on the stand-in? | why |
|---|---|---|
| Is the pipeline leakage-free, deterministic, contract-compliant? | **yes** | properties of code, not of data |
| Does the evaluation protocol (purge 600, 8 blocks, paired stats, PBO) behave correctly? | **yes** | validated by negative controls (§2) |
| Is 104 columns better than 60? Is HGBM better than logit? | **only relative to this generator** | the generator's signal-to-noise is not the market's |
| Is the +0.017 ensemble gain real? | **no** | round 4 already showed it does not transfer |
| Will any of this score on the leaderboard? | **no** | unanswered until the real CSV is scored |

So the honest claim for the shipped package stays: *a validated pipeline*, hold-out 0.6572 on
synthetic data, ready to be re-fitted. `README.md` now carries the real-data run as the first
item of the roadmap, with the exact command sequence.

**New gates so the real run cannot silently go wrong**

* `training/schema_check.py` — validates a new CSV before any experiment: required columns,
  parseable strictly-increasing `time`, bar length, labels ⊂ {−1,0,1}, trailing unlabelled
  rows, duplicate rows (blocking), class mix, missingness, and **whether the inputs the shipped
  model needs are present**. It exits non-zero on a blocking problem. On the synthetic file it
  reports the expected facts *and* one real issue: 624 calendar gaps larger than 1.5 bars (the
  largest 64 h) that row-based lags and z-scores do not reset across — see §6.
* `training/finalize.py --members ... --offsets ...` — every round-5 variant can be built as a
  package without code edits, so the real-data run is `schema_check` → `evaluate` → `finalize`.

## 2. Decision rules aligned with each reported metric — tested, rejected

The review's §3 argues thresholds are "free" because MCC, Macro-F1 and Balanced Accuracy are
threshold-dependent. Implemented in `training/decisions.py` (all fitted leave-one-block-out, so
a rule never scores a block it was fitted on): offsets fitted for MCC / balanced accuracy,
per-class thresholds fitted for Macro-F1 / MCC / balanced accuracy, and a meta-labeling filter
(secondary logistic model on primary-probability features, one frozen threshold, coverage
reported). Eight blocks, stride 3:

| variant | score | AUC (hard) | Macro-F1 | MCC | BAcc | coverage |
|---|---|---|---|---|---|---|
| champion (offsets for score) | **0.6083** | 0.6770 | 0.5395 | **0.3592** | 0.5650 | 0.65 |
| champion_f1 | 0.6045 | 0.6710 | 0.5379 | 0.3572 | 0.5537 | 0.62 |
| champion_balacc | 0.6026 | 0.6818 | 0.5234 | 0.3411 | **0.5788** | 0.69 |
| champion_mcc | 0.5888 | 0.6564 | 0.5212 | 0.3485 | 0.5303 | 0.62 |
| champion_meta | 0.5823 | 0.6567 | 0.5079 | 0.3461 | 0.5289 | 0.53 |
| champion_offmcc | 0.5786 | 0.6511 | 0.5062 | 0.3508 | 0.5181 | 0.60 |

**No rule improved its own target.** The reason is the metric definition: this repo's "AUC" is
computed from **hard labels**, so `AUC_c = (recall_c + specificity_c)/2` — a degenerate ROC with
one operating point. Moving the boundary therefore moves AUC, Macro-F1 and MCC *together*; they
are not independent knobs. The only genuine trade is along one frontier, and the score-fitted
offsets already sit at its score-optimal end (balanced accuracy can be bought, at 0.6 points of
score). Two consequences:

* the review's premise that "two of the four metrics are free" does not hold **for this
  scoring convention**; had the leaderboard used probability AUC, it would;
* the package therefore keeps the offset rule, and the frontier (coverage 0.53–0.69) is now
  measured rather than assumed.

The meta-labeling filter is the one place where the review's mechanism *could* have paid — and
it did not: filtering to 53 % coverage cost 2.6 points of score. It shrinks the model towards
"say 0", which the score punishes because class 0 has the lowest F1 weight in a 3-class macro
average here.

## 3. Capacity, honestly chosen: nested stability selection

The 104-column champion was selected by a GA that looked at the whole search region, so
re-evaluating "the champion column set" is not a control for capacity. `training/selection_stability.py`
re-derives the set **inside each block's training rows**: 20 moving-window subsamples, one-vs-rest
L1 logistic per sample, keep features selected in ≥60 % of subsamples, cap at *K*. Evaluation
touches nothing. (Realised: 25 and 56 columns on average.)

| variant | score | columns/block |
|---|---|---|
| champion (104, GA-selected — optimistic) | 0.6083 | 104 |
| nested_ss60 | 0.6043 | 55.9 |
| nested_ss25 | 0.5645 | 25.0 |

A 25-column model chosen honestly loses ~4.4 points; ~56 columns is within 0.4 of the
(optimistically selected) 104. Consistent with the earlier parsimony experiments: most of the
104 columns carry little, but 25 is too few to stabilise the rare `+1` class. No change shipped.

## 4. Overfitting audit: PBO per experiment family

`training/metrics_ext.py` implements CSCV PBO (Bailey et al. 2014) over the per-block score
matrix of every logged comparison, plus the Gaussian expected-maximum deflation helper.

| family (file) | candidates | PBO | mean OOS rank |
|---|---|---|---|
| ensemble_confirm | 5 | **0.486** | 0.55 |
| evaluation_models | 9 | **0.414** | 0.64 |
| evaluation | 7 | 0.171 | 0.71 |
| ensemble_b | 5 | 0.086 | 0.87 |
| ensemble_c | 5 | 0.043 | 0.91 |
| decisions_a | 6 | 0.029 | 0.97 |
| ensemble_a / d, evaluation_confirm, nested_a | 3–5 | 0.000 | 0.75–0.92 |

Read carefully, this **corroborates round 4's transfer failure**: the ensemble confirmation
family — the one whose winner was shipped-to-candidate — has PBO 0.49, i.e. its in-sample winner
lands in the worse half about half the time. The nested-selection family and the decision-rule
family have PBO ≈ 0 and mean rank ≈ 0.9, so those conclusions ("25 columns is worse", "the
offset rule is at the frontier") are the ones least likely to be selection noise. With 8 blocks
the estimate is coarse and only 3–9 candidates per family, so PBO is a tripwire here, not a
p-value — it becomes decisive for searches reporting hundreds of trials, which is exactly the
GA's situation (`reports/ea_run.json` reports 126 fitness evaluations; its PBO cannot be
computed from the logged data because only per-fold-averaged fitnesses were stored — fixed for
future runs by logging every candidate's per-block score, see §6).

## 5. Where the model works: regime-conditional hold-out

`training/regime_report.py` scores the hold-out tail by exogenous regimes (volatility terciles,
trend sign, session third) and per true class. Headline: **the two AUCs differ by +0.13** —
hard-label 0.677 vs probability ROC-AUC 0.812 (score 0.658 vs 0.709). The model's ranking of
rows is much better than its single operating point suggests: there is real information in the
probabilities that the hard-label score does not reward.

| slice | rows | score | AUC (prob) | Macro-F1 | MCC |
|---|---|---|---|---|---|
| vol tercile 0 (low) | 3895 | 0.5853 | 0.7721 | 0.5338 | 0.3149 |
| vol tercile 1 | 4139 | **0.6420** | 0.7930 | 0.5886 | 0.3814 |
| vol tercile 2 (high) | 3896 | 0.6032 | 0.7713 | 0.5300 | 0.3562 |
| downtrend / flat | 7345 | **0.6593** | 0.8239 | 0.6017 | 0.4155 |
| uptrend | 4585 | 0.5831 | 0.7470 | 0.5233 | 0.3035 |

Per true class: recall 0.592 / 0.660 / 0.599 for −1 / 0 / +1, precision 0.782 / 0.575 / 0.470.
The rare `+1` side is where the loss concentrates (precision 0.47), and up-trends are 7.6 points
worse than down-trends — plausible for a mean-reversion-heavy feature set, and the kind of
statement a regime-conditional product would need.

## 6. What would change the answer (and what cannot)

1. **Run on the real CSV.** `training/schema_check.py` → `training/evaluate.py` (8 blocks,
   paired, PBO) → `training/finalize.py`. Nothing else in this repo needs to change; the
   champion artifacts will be replaced by what the real data supports.
2. **Calendar-gap handling.** The schema check found 624 gaps on the synthetic file; on a real
   crypto file (exchange outages, maintenance windows) row-based lags would splice across them.
   A gap-aware variant (reset or NaN-mask lags at multi-bar gaps, then impute) is the first
   feature change to test, and it is testable **without** new data sources.
3. **New information, one source at a time.** Cross-sectional ranks across symbols and deeper
   microstructure (cancel-to-trade, queue imbalance beyond levels 1/2/5, sweep pressure) are the
   only mechanisms that can raise *probability* AUC. Pre-register the mechanism, add one source,
   score the hold-out once.
4. **Distil the ensemble.** If a future ensemble gain ever survives the hold-out, train one HGBM
   on the blend's soft labels instead of shipping two artifacts.
5. **What cannot help:** more members, more seeds, more GA generations on the same 48 000 rows.
   Round 4 measured why, and §4's PBO puts a number on the risk.

## 7. Reproduce

```bash
python training/schema_check.py --expected-features submission/package/artifacts/features.json
python training/evaluate.py --blocks 8 --stride 3 \
    --variants champion,champion_f1,champion_mcc,champion_balacc,champion_offmcc,champion_meta \
    --out reports/decisions_a.json
python training/evaluate.py --blocks 8 --stride 3 \
    --variants champion,nested_ss25,nested_ss60 --out reports/nested_a.json
python training/regime_report.py            # hold-out metrics per regime + both AUCs
python - <<'PY'                             # PBO per experiment family
import glob, json
from training.metrics_ext import pbo_from_report
for f in sorted(glob.glob('reports/*.json')):
    try:
        print(f, pbo_from_report(f))
    except KeyError:
        pass
PY
```

Tests: `python -m pytest tests -q` (23 tests; round 5 adds decision-rule determinism and
metric alignment, PBO signal-vs-noise, threshold-free AUC, stability selection, and the
schema gate).
