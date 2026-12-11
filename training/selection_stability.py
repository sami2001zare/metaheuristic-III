"""Stability selection *inside* each evaluation block's training rows (round 5).

Why nested
----------
The 104-column champion was chosen by a GA that looked at the whole search region.  Any
evaluation that reuses those columns inherits that choice, so "the champion column set" is not
a fair control for "fewer columns": the smaller set must be re-derived from scratch inside the
rows the block is allowed to learn from.

Protocol implemented here (per block):

    train rows T  ->  B subsamples of size ``frac * |T|`` drawn as contiguous time windows
                      (a bootstrap of rows would leak across the purge gap and destroy the
                      temporal structure the model relies on)
                   ->  per subsample: one-vs-rest L1 logistic regression, keep features with a
                      non-zero coefficient for any class
                   ->  frequency f_j = share of subsamples that kept feature j
                   ->  select {j : f_j >= threshold}, then the ``cap`` most frequent
                   ->  refit the champion model on T with only those columns

The evaluation block is untouched by all of this: the selection sees only T.
"""

from __future__ import annotations

import numpy as np

__all__ = ["stability_select", "select_nested_columns"]


def _contiguous_windows(n: int, k: int, rng) -> list:
    """Split ``range(n)`` into ``k`` contiguous chunks (keeps time order inside a chunk)."""
    edges = np.linspace(0, n, k + 1).astype(int)
    return [np.arange(edges[i], edges[i + 1]) for i in range(k)]


def stability_select(X: np.ndarray, y: np.ndarray, n_iter: int = 20, frac: float = 0.5,
                     threshold: float = 0.6, cap: int = 25, C: float = 0.05,
                     seed: int = 0) -> dict:
    """Frequency of L1-selected features over contiguous resamples of the training rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    n, p = X.shape
    # median imputation inside the training rows only (the champion model imputes too; the
    # L1 screen must not see NaNs, and the fill values must come from the same rows)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isfinite(X), X, med)
    rng = np.random.default_rng(seed)
    n_keep = max(int(frac * n), 200)
    chunks = _contiguous_windows(n, max(1, int(round(1.0 / frac))), rng)
    freq = np.zeros(p, dtype=float)
    used = 0
    for it in range(n_iter):
        # draw a contiguous block of chunks: this keeps the sample time-ordered and is a
        # moving-window bootstrap rather than an i.i.d. resample
        start = int(rng.integers(0, max(1, len(chunks))))
        idx = np.concatenate([chunks[(start + j) % len(chunks)]
                              for j in range(max(1, int(np.ceil(n_keep / max(1, n // len(chunks))))))])
        idx = idx[:n_keep]
        if len(np.unique(y[idx])) < 3:
            continue
        sc = StandardScaler().fit(X[idx])
        Z = sc.transform(X[idx])
        chosen = np.zeros(p, dtype=bool)
        for cls in (-1, 0, 1):
            target = (y[idx] == cls).astype(int)
            if target.min() == target.max():
                continue
            clf = LogisticRegression(l1_ratio=1.0, C=C, solver="liblinear",
                                     class_weight="balanced", max_iter=200,
                                     random_state=int(rng.integers(0, 10 ** 6)))
            clf.fit(Z, target)
            chosen |= np.abs(clf.coef_).ravel() > 1e-12
        freq += chosen
        used += 1
    if used == 0:
        return {"support": np.zeros(p, dtype=bool), "frequency": freq, "n_used": 0}
    freq /= used
    support = freq >= threshold
    if support.sum() > cap:                       # keep the most stable ones
        order = np.argsort(-freq, kind="mergesort")
        support = np.zeros(p, dtype=bool)
        support[order[:cap]] = True
    return {"support": support, "frequency": freq, "n_used": used}


def select_nested_columns(X: np.ndarray, y: np.ndarray, names: list, **kw) -> dict:
    """Run :func:`stability_select` and map the mask back to feature names."""
    res = stability_select(X, y, **kw)
    cols = [names[i] for i in np.flatnonzero(res["support"])]
    freq = {names[i]: float(res["frequency"][i]) for i in np.argsort(-res["frequency"])[:40]}
    return {"columns": cols, "n_selected": len(cols), "n_used": res["n_used"],
            "frequency": freq}
