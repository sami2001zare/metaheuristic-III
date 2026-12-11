"""Metric-aligned decision rules (round 5).

Why this exists
---------------
The ``ea_sdk`` metrics compute **hard-label** AUC / Macro-F1 / MCC / Balanced-Accuracy.
With hard labels an ROC curve degenerates to one operating point, so all four numbers are
threshold-dependent: moving the decision boundary changes all of them at once.  The shipped
package uses a 2-parameter *log-prior offset* tuned for ``0.5*(AUC + Macro-F1)``.  That is one
particular combination; the leaderboard also reports MCC and Balanced Accuracy, which reward a
different operating point.

Nothing here looks at new data: every rule is fitted on probabilities the caller already holds,
and in the evaluation harness those are always out-of-sample for the block being scored
(see ``training/evaluate.py::score_variant`` — leave-one-block-out) or inner-OOF inside the
training rows (``training/finalize.py``).  A rule is a lookup table at inference time, so the
cost of using it is zero.

Rules
-----
``offset`` / ``offset_mcc`` / ``offset_balacc``
    ``argmax_k log p_k + a_k`` with offsets fitted for the mean score / MCC / balanced
    accuracy respectively.
``f1_thresholds`` / ``mcc_thresholds`` / ``balacc_thresholds``
    per-class thresholds ``T_k``: predict ``argmax_k (p_k - T_k)``.  Fitted by coordinate
    ascent over a grid (at most three passes), each pass sweeping one class at a time.
``meta_filter``
    secondary "should we act on this call" model: a small logistic regression on features
    derived from the primary probabilities predicts whether the primary call is *correct*.
    Rows whose meta-probability is below a frozen threshold are emitted as ``0`` (flat).
    The threshold is set from a pre-registered precision target, and coverage is always
    reported next to the metrics so a high score at low coverage cannot be mistaken for a
    better product.

All fits are deterministic given ``seed``; ties are broken by the primary metric then MCC.
"""

from __future__ import annotations

import numpy as np

from ea_sdk import metrics

__all__ = ["KINDS", "fit", "apply", "meta_features", "coverage", "fit_meta_filter",
           "apply_meta_filter", "DECISION_KINDS"]

KINDS = ("offset", "offset_mcc", "offset_balacc", "f1_thresholds", "mcc_thresholds",
         "balacc_thresholds", "identity", "argmax", "overall",
         "meta_filter")

#: metric name -> objective used when fitting a rule
OBJECTIVES = {
    "offset": "score",
    "offset_mcc": "mcc",
    "offset_balacc": "balanced_accuracy",
    "f1_thresholds": "macro_f1",
    "mcc_thresholds": "mcc",
    "balacc_thresholds": "balanced_accuracy",
}


def _objective(y, pred, name: str) -> float:
    """Primary metric plus a small MCC nudge so that flat regions are not ambiguous."""
    if name == "mcc":
        return metrics.mcc(y, pred)
    if name == "balacc" or name == "balanced_accuracy":
        return metrics.balanced_accuracy(y, pred)
    if name == "macro_f1" or name == "f1":
        return metrics.macro_f1(y, pred)
    return metrics.score_variants(y, pred)["score_mean"] + 0.02 * metrics.mcc(y, pred)


def _labels() -> np.ndarray:
    return np.asarray(metrics.CLASSES, dtype=int)


def apply(proba: np.ndarray, kind: str, params) -> np.ndarray:
    """Turn probabilities into labels with a fitted rule (pure lookup, no fitting)."""
    p = np.asarray(proba, dtype=float)
    labels = _labels()
    if kind in ("identity", "argmax"):
        return labels[np.argmax(p, axis=1)]
    if kind == "thresholds":                       # legacy alias, round-2 rule
        val = params.get("thresholds", params) if isinstance(params, dict) else params
        T = np.asarray(val, dtype=float).reshape(1, 3)
        return labels[np.argmax(p - T, axis=1)]
    if kind.endswith("_thresholds"):
        val = params.get("thresholds", params) if isinstance(params, dict) else params
        T = np.asarray(val, dtype=float).reshape(1, 3)
        return labels[np.argmax(p - T, axis=1)]
    if kind.startswith("offset"):
        val = params.get("offset", params) if isinstance(params, dict) else params
        off = np.asarray(val, dtype=float).reshape(1, 3)
        return labels[np.argmax(np.log(np.clip(p, 1e-12, None)) + off, axis=1)]
    if kind == "overall":
        v = params.get("t", 1.0) if isinstance(params, dict) else params
        t = float(v)
        side = np.where(p[:, 2] >= p[:, 0], 1, -1)
        emit = np.maximum(p[:, 0], p[:, 2]) >= t * p[:, 1]
        return np.where(emit, side, 0).astype(int)
    if kind == "meta_filter":
        return apply_meta_filter(p, params)
    raise KeyError(f"unknown decision kind {kind!r}")


# ---------------------------------------------------------------------------------
# offset / threshold fitting
# ---------------------------------------------------------------------------------
def _fit_offsets(proba, y, metric: str, seed=0) -> np.ndarray:
    from scipy.optimize import minimize

    def obj(z):
        pred = apply(proba, "offset", np.array([z[0], z[1], 0.0]))
        return -_objective(y, pred, metric)

    best, best_val = np.zeros(2), obj(np.zeros(2))
    grid = np.linspace(-1.5, 2.5, 9)
    for a in grid:
        for b in grid:
            v = obj(np.array([a, b]))
            if v < best_val:
                best, best_val = np.array([a, b]), v
    res = minimize(obj, best, method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 500})
    z = res.x if res.fun < best_val else best
    return np.array([z[0], z[1], 0.0])


def _fit_thresholds(proba, y, metric: str, seed=0, passes: int = 2) -> np.ndarray:
    """Per-class thresholds fitted in *probability* space.

    ``argmax_k (p_k - T_k)`` is invariant to adding a constant to all ``T_k``, so one
    threshold is fixed (class 0 -> 0) and the other two are fitted.  A 2-D Nelder-Mead from
    every corner of a coarse grid is followed by a coordinate-ascent polish; a pure
    coordinate ascent was tried first and got stuck in the all-flat corner, which is a
    known trap because moving one threshold at a time can look locally optimal.
    """
    from scipy.optimize import minimize

    def obj_raw(z):
        return _objective(y, apply(proba, "thresholds", np.array([z[0], 0.0, z[1]])), metric)

    # starts are *probability-space* candidates: a class is preferred over class 0 when
    # ``p_k - T_k > p_0``, i.e. ``T_k`` is a class-0-relative margin.  The value set is
    # deliberately inside the observed probability range: the old pure-coordinate ascent
    # started at T = 1/3 for all three classes, which (up to a constant) is T = (0, 0, 0)
    # and got stuck emitting class 0 everywhere.
    starts = [np.zeros(2)] + [np.array([a, b]) for a in (-0.3, -0.15, 0.0, 0.15, 0.3)
                              for b in (-0.3, -0.15, 0.0, 0.15, 0.3)]

    best_val = obj_raw(np.zeros(2))          # maximise the objective, never a negated copy
    best = np.zeros(2)
    for z0 in starts:
        res = minimize(lambda z: -obj_raw(z), z0, method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 300})
        val = -float(res.fun)
        if val > best_val:
            best, best_val = np.asarray(res.x), val
    grid = np.round(np.arange(-0.45, 0.4501, 0.015), 4)
    T = np.array([best[0], 0.0, best[1]])
    for _ in range(passes):
        improved = False
        for k in (0, 2):
            for t in grid:
                cand = T.copy()
                cand[k] = t
                val = obj_raw(np.array([cand[0], cand[2]]))
                if val > best_val + 1e-9:
                    best_val, T, improved = val, cand, True
        if not improved:
            break
    return T


# ---------------------------------------------------------------------------------
# meta-labeling: "is this primary call worth acting on?"
# ---------------------------------------------------------------------------------
def meta_features(proba: np.ndarray) -> np.ndarray:
    """<10 features summarising one primary probability row (no fitted state)."""
    p = np.clip(np.asarray(proba, dtype=float), 1e-9, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    side = np.where(p[:, 2] >= p[:, 0], 1, -1)
    p_side = np.maximum(p[:, 0], p[:, 2])
    margin = p_side - p[:, 1]
    ent = -(p * np.log(p)).sum(axis=1)
    srt = np.sort(p, axis=1)
    return np.column_stack([
        np.log(p[:, 0]), np.log(p[:, 1]), np.log(p[:, 2]),
        p_side, margin, ent, srt[:, -1] - srt[:, -2], side * p_side,
    ])


def fit_meta_filter(proba: np.ndarray, y: np.ndarray, seed=0,
                    target_precision: float = 0.65, min_coverage: float = 0.10) -> dict:
    """Fit the secondary correctness model and freeze **one** threshold.

    The rule is pre-registered: choose the cut that maximises MCC of the *filtered* signal
    (primary side, kept only where the meta-model is confident enough, otherwise flat), with
    ``min_coverage`` of the rows required to stay actionable.  Reports whether the resulting
    precision also clears ``target_precision`` (``target_met``) but does not select on it —
    selecting on precision would silently trade coverage for a headline number, which is
    exactly the failure mode this filter is supposed to expose.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=int)
    if len(y) == 0:
        return {"kind": "meta_filter", "threshold": 0.0, "target_met": False,
                "target_precision": target_precision, "coef": [], "intercept": []}
    primary = apply(p, "identity", None)
    correct = (primary == y).astype(int)
    Z = meta_features(p)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=0.5, class_weight="balanced", max_iter=300))
    clf.fit(Z, correct)
    pc = clf.predict_proba(Z)[:, 1]

    grid = np.round(np.arange(0.05, 0.951, 0.01), 3)
    base_cov = float(np.mean(primary != 0))
    best = {"threshold": 0.0, "mcc": metrics.mcc(y, primary), "precision": 0.0,
            "coverage": base_cov}
    best["precision"] = float(np.mean(primary[primary != 0] == y[primary != 0])) \
        if base_cov > 0 else 0.0
    for t in grid:
        take = pc >= t
        cov = float(np.mean(take & (primary != 0)))
        if cov < min_coverage:
            continue
        pred = np.where(take, primary, 0)
        m = metrics.mcc(y, pred)
        if m > best["mcc"] + 1e-9:
            best = {"threshold": float(t), "mcc": m,
                    "precision": float(np.mean(primary[take] == y[take])) if take.any() else 0.0,
                    "coverage": cov}
    best["target_met"] = bool(best["precision"] >= target_precision)
    lr = clf.steps[-1][1]
    scaler = clf.steps[0][1]
    return {"kind": "meta_filter", "threshold": best["threshold"],
            "mu": np.asarray(scaler.mean_, dtype=float).tolist(),
            "sd": np.sqrt(np.asarray(scaler.var_, dtype=float)).tolist(),
            "target_met": bool(best["target_met"]),
            "target_precision": float(target_precision),
            "min_coverage": float(min_coverage),
            "fit_mcc": float(best["mcc"]), "fit_precision": float(best["precision"]),
            "coverage": float(best["coverage"]),
            "fit_coverage": float(best["coverage"]),
            "coef": np.asarray(lr.coef_).ravel().tolist(),
            "intercept": float(np.asarray(lr.intercept_).ravel()[0])}


def apply_meta_filter(proba: np.ndarray, spec: dict) -> np.ndarray:
    """Apply a frozen meta-model + threshold; rows below the cut become flat (0)."""
    p = np.asarray(proba, dtype=float)
    primary = apply(p, "identity", None)
    coef = np.asarray(spec.get("coef", []), dtype=float)
    if coef.size == 0:
        return primary
    Z = meta_features(p)
    # the coefficients live in standardised space, so the spec carries the scaler statistics
    # fitted on the training rows; applying them is a pure function of ``proba``
    mu = np.asarray(spec.get("mu", np.zeros(Z.shape[1])), dtype=float)
    sd = np.asarray(spec.get("sd", np.ones(Z.shape[1])), dtype=float)
    z = (Z - mu) / np.where(sd > 0, sd, 1.0)
    logit = z @ coef + float(spec.get("intercept", 0.0))
    pc = 1.0 / (1.0 + np.exp(-np.clip(logit, -40, 40)))
    take = (pc >= float(spec.get("threshold", 0.0))) & (primary != 0)
    return np.where(take, primary, 0).astype(int)


def coverage(pred: np.ndarray) -> float:
    """Fraction of rows on which the model commits to a direction (-1 or +1)."""
    pred = np.asarray(pred)
    return float(np.mean(pred != 0)) if len(pred) else 0.0


# ---------------------------------------------------------------------------------
# uniform entry point
# ---------------------------------------------------------------------------------
def fit(proba: np.ndarray, y: np.ndarray, kind: str, seed: int = 0) -> dict:
    """Fit decision rule ``kind``; returns a JSON-serialisable spec."""
    p = np.asarray(proba, dtype=float)
    y = np.asarray(y, dtype=int)
    if kind == "meta_filter":
        return fit_meta_filter(p, y, seed=seed)
    if kind == "identity" or kind == "argmax":
        return {"kind": "identity"}
    if kind == "overall":
        from training import core
        return {"kind": "overall", "t": float(core.fit_overall_threshold(p, y))}
    if kind.endswith("_thresholds"):
        metric = {"f1_thresholds": "macro_f1", "mcc_thresholds": "mcc",
                  "balacc_thresholds": "balacc"}[kind]
        return {"kind": kind, "thresholds": _fit_thresholds(p, y, metric, seed).tolist()}
    metric = OBJECTIVES.get(kind, "score")
    return {"kind": kind if kind.startswith("offset") else "offset",
            "offset": _fit_offsets(p, y, metric, seed).tolist()}


DECISION_KINDS = KINDS
