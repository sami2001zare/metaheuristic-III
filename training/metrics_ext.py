"""Probability-based metrics and the overfitting audit (round 5).

Two separate jobs, both about *not fooling ourselves*.

1. **Two different "AUC"s.** ``ea_sdk.metrics`` computes an OVR AUC from **hard labels** — with
   one operating point the ROC curve degenerates, so the value equals
   ``(recall_c + specificity_c) / 2``.  That number is threshold-dependent and cannot exceed
   the separation of the underlying probabilities.  The standard probability ROC-AUC is
   threshold-free.  This module reports both, so the report never hides which one moved.

2. **Selection-noise audit.** Rounds 2–4 ran a GA, 24 tuned HGB grids, 18 ensemble variants and
   six decision rules — the trial count is large enough that a +0.02 can be selection noise.
   ``pbo`` implements the CSCV probability of backtest overfitting (Bailey, Borwein, López de
   Prado & Zhu 2014) over the per-block score matrix, and ``deflated_score`` implements the
   Deflated Sharpe Ratio idea for our bounded score: it compares the best variant's mean score
   with the expected maximum under pure noise, given the number of trials.
"""

from __future__ import annotations

import itertools
import numpy as np

__all__ = ["prob_auc_macro", "metric_bundle", "stoch_pbo", "pbo_from_report",
           "deflated_score"]


# ---------------------------------------------------------------------------------
# probability-based AUC
# ---------------------------------------------------------------------------------
def prob_auc_macro(y, proba) -> float:
    """Macro one-vs-rest ROC-AUC from probabilities (ties/absent classes -> 0.5)."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y, dtype=int)
    p = np.asarray(proba, dtype=float)
    scores = []
    for k, c in enumerate((-1, 0, 1)):
        pos = y == c
        if pos.all() or (~pos).all():
            scores.append(0.5)
            continue
        scores.append(float(roc_auc_score(pos.astype(int), p[:, k])))
    return float(np.mean(scores))


def metric_bundle(y, pred, proba=None) -> dict:
    """Hard-label metrics plus, when probabilities are given, the threshold-free AUC."""
    from ea_sdk import metrics

    out = {"score_hard_auc": metrics.score_variants(y, pred)["score_mean"],
           "auc_hard": metrics.hard_label_auc_macro(y, pred),
           "macro_f1": metrics.macro_f1(y, pred),
           "mcc": metrics.mcc(y, pred),
           "balanced_accuracy": metrics.balanced_accuracy(y, pred)}
    if proba is not None:
        pa = prob_auc_macro(y, proba)
        out["auc_prob"] = pa
        out["score_prob_auc"] = 0.5 * (pa + out["macro_f1"])
    return out


# ---------------------------------------------------------------------------------
# CSCV probability of backtest overfitting
# ---------------------------------------------------------------------------------
def stoch_pbo(M: np.ndarray, n_splits: int = 8, seed: int = 0) -> dict:
    """CSCV PBO for a ``(n_trials, n_blocks)`` matrix of *higher-is-better* scores.

    All ``C(n_splits, n_splits/2)`` ways of splitting the blocks into an in-sample set S and
    its complement S̄ are enumerated.  On each split the trial with the best in-sample mean is
    selected, and its out-of-sample rank (uniform in ``(0, 1]``) is recorded.  PBO is the
    fraction of splits where the selected trial lands in the worse-than-median half
    out of sample, i.e. ``logit(OOS rank of the IS winner) <= 0``.

    A trial set of 1 has undefined PBO (returns ``nan``); with very few blocks the estimate is
    coarse and should be read as an order of magnitude, not a p-value.
    """
    M = np.asarray(M, dtype=float)
    n_trials, n_blocks = M.shape
    if n_trials < 2:
        return {"pbo": float("nan"), "n_trials": n_trials, "n_splits": 0,
                "note": "single candidate: PBO undefined"}
    if n_blocks < 4:
        return {"pbo": float("nan"), "n_trials": n_trials, "n_splits": 0,
                "note": "need at least 4 blocks"}
    half = n_blocks // 2
    splits = list(itertools.combinations(range(n_blocks), half))
    if len(splits) > 4000:                                  # keep the runtime bounded
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(splits), 4000, replace=False)
        splits = [splits[i] for i in sorted(keep)]
    logits, ranks = [], []
    for s in splits:
        s = list(s)
        comp = [j for j in range(n_blocks) if j not in s]
        is_mean = M[:, s].mean(axis=1)
        oos_mean = M[:, comp].mean(axis=1)
        best = int(np.argmax(is_mean))
        order = np.argsort(oos_mean, kind="mergesort")
        rank = float(np.where(order == best)[0][0] + 1) / n_trials    # 1 = worst .. 1 = best
        rank = min(max(rank, 1.0 / n_trials), 1.0)
        ranks.append(rank)
        logits.append(np.log(rank / (1.0 - rank + 1e-12)))
    logits = np.asarray(logits)
    overfit = float(np.mean(logits <= 0.0))
    return {"pbo": overfit, "n_trials": int(n_trials), "n_blocks": int(n_blocks),
            "n_splits": len(splits), "mean_rank": float(np.mean(ranks)),
            "median_logit": float(np.median(logits)),
            "note": "PBO = share of splits where the in-sample winner lands in the worse "
                    "half out of sample"}


def pbo_from_report(path: str, metric: str = "score_mean") -> dict:
    """Convenience wrapper: read an ``evaluate.py`` JSON and audit its variant matrix."""
    import json
    import os

    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    names, rows = [], []
    for name, r in d["variants"].items():
        vals = [b.get(metric) for b in r["per_block"]]
        if any(v is None for v in vals):
            continue
        names.append(name)
        rows.append(vals)
    res = stoch_pbo(np.asarray(rows, dtype=float))
    res.update({"file": os.path.basename(path), "metric": metric, "trials": names})
    return res


# ---------------------------------------------------------------------------------
# deflated score: is the best result explainable by the number of trials?
# ---------------------------------------------------------------------------------
def deflated_score(scores: np.ndarray, n_trials: int, trial_scores=None) -> dict:
    """Expected best-of-``n_trials`` under noise, versus the observed best.

    With block-level means ``s_i`` and standard error ``se`` of the *difference* between
    variants, the winner is only interesting if it clears the null's expected maximum.  We
    approximate the null maximum by the Gaussian order statistic

        E[max of n trials] ~ sigma * (Phi^-1(1 - 1/(n+1)))

    with ``sigma`` = standard deviation of the *trial* scores around their mean (a proxy for
    how much of the spread is noise), and report both the raw margin and the deflated margin.
    """
    from scipy.stats import norm

    s = np.asarray(scores, dtype=float)
    if len(s) < 2 or n_trials < 2:
        return {"deflated": float("nan"), "n_trials": n_trials}
    sigma = float(np.std(s, ddof=1)) / np.sqrt(max(len(s), 1))   # SE of a mean trial score
    expected_max = sigma * float(norm.ppf(1.0 - 1.0 / (n_trials + 1)))
    best = float(np.max(s))
    med = float(np.median(s))
    return {"best": best, "median": med, "sigma": sigma,
            "expected_max_under_noise": expected_max,
            "raw_margin": best - med,
            "deflated_margin": (best - med) - expected_max,
            "deflated": float((best - med) / expected_max) if expected_max > 0 else float("nan"),
            "n_trials": int(n_trials)}
