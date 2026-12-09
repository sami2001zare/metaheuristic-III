"""Official-style evaluation metrics for the three-class (-1, 0, 1) task.

The leaderboard score is built from **hard labels only** (never probabilities):

* ``auc_macro``  -- one-vs-rest ROC-AUC averaged over the classes present in the
  ground truth, computed from the integer predictions.  With hard labels an ROC
  curve degenerates to a single operating point, so

      AUC_c = (Recall_c + Specificity_c) / 2 = BalancedAccuracy treated as OVR.

  A class missing from the ground truth contributes a neutral 0.5.
* ``macro_f1``  -- unweighted mean of the per-class F1 scores over all three
  classes; a class the model never predicts contributes 0.
* ``score``     -- the ranking metric.  The exact leaderboard formula is not
  published, so we use the mean of the two components, which is the natural
  reading of "score is a combination of AUC and Macro-F1".  :func:`score_variants`
  also returns a product and a harmonic-mean variant so that a model selection
  decision can be checked for robustness against the exact formula.
* ``mcc``       -- tie-breaker only.
"""

from __future__ import annotations

import numpy as np

CLASSES = (-1, 0, 1)

__all__ = [
    "CLASSES",
    "confusion",
    "per_class_report",
    "hard_label_auc_macro",
    "macro_f1",
    "mcc",
    "balanced_accuracy",
    "score_variants",
    "evaluate",
]


def _as_int_array(y) -> np.ndarray:
    return np.asarray(list(y) if not isinstance(y, np.ndarray) else y, dtype=int).ravel()


def confusion(y_true, y_pred) -> np.ndarray:
    """3x3 confusion matrix, rows = truth, cols = prediction, ordered (-1, 0, 1)."""
    y_true = _as_int_array(y_true)
    y_pred = _as_int_array(y_pred)
    idx_t = np.searchsorted(np.asarray(CLASSES), y_true)
    idx_p = np.searchsorted(np.asarray(CLASSES), y_pred)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (idx_t, idx_p), 1)
    return cm


def per_class_report(y_true, y_pred) -> dict:
    """Precision / recall / F1 / support for each class, keyed by class value."""
    cm = confusion(y_true, y_pred)
    out = {}
    for k, c in enumerate(CLASSES):
        c = int(c)
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        support = int(cm[k, :].sum())
        precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        out[c] = {
            "precision": precision,
            "recall": recall,
            "f1": float(f1),
            "support": support,
            "predicted": int(cm[:, k].sum()),
        }
    return out


def hard_label_auc_macro(y_true, y_pred) -> float:
    """Macro one-vs-rest ROC-AUC computed on integer predictions."""
    y_true = _as_int_array(y_true)
    y_pred = _as_int_array(y_pred)
    aucs = []
    for c in CLASSES:
        pos = y_true == c
        n_pos = int(pos.sum())
        n_neg = int((~pos).sum())
        if n_pos == 0 or n_neg == 0:      # class absent from truth -> neutral 0.5
            aucs.append(0.5)
            continue
        pred_pos = y_pred == c
        tp = float(np.sum(pred_pos & pos))
        fp = float(np.sum(pred_pos & ~pos))
        recall = tp / n_pos
        specificity = 1.0 - fp / n_neg
        aucs.append((recall + specificity) / 2.0)
    return float(np.mean(aucs))


def macro_f1(y_true, y_pred) -> float:
    rep = per_class_report(y_true, y_pred)
    return float(np.mean([rep[int(c)]["f1"] for c in CLASSES]))


def balanced_accuracy(y_true, y_pred) -> float:
    rep = per_class_report(y_true, y_pred)
    present = [rep[int(c)]["recall"] for c in CLASSES if rep[int(c)]["support"] > 0]
    return float(np.mean(present)) if present else 0.0


def mcc(y_true, y_pred) -> float:
    """Multiclass Matthews correlation coefficient."""
    cm = confusion(y_true, y_pred).astype(np.float64)
    t = cm.sum(axis=1)
    p = cm.sum(axis=0)
    n = cm.sum()
    if n == 0:
        return 0.0
    cov_ytyp = np.trace(cm) * n - np.dot(t, p)
    cov_ypyp = n * n - np.dot(p, p)
    cov_ytyt = n * n - np.dot(t, t)
    denom = np.sqrt(cov_ypyp * cov_ytyt)
    return float(cov_ytyp / denom) if denom > 0 else 0.0


def score_variants(y_true, y_pred) -> dict:
    """Return the score components and the three plausible combination formulas."""
    auc = hard_label_auc_macro(y_true, y_pred)
    f1 = macro_f1(y_true, y_pred)
    return {
        "auc": auc,
        "macro_f1": f1,
        "score_mean": 0.5 * (auc + f1),
        "score_product": auc * f1,
        "score_hmean": (2 * auc * f1 / (auc + f1)) if (auc + f1) > 0 else 0.0,
    }


def evaluate(y_true, y_pred) -> dict:
    """Full metric bundle used in every experiment log."""
    y_true = _as_int_array(y_true)
    y_pred = _as_int_array(y_pred)
    if y_true.size == 0:
        return {"n": 0}
    res = {"n": int(y_true.size)}
    res.update(score_variants(y_true, y_pred))
    res["mcc"] = mcc(y_true, y_pred)
    res["balanced_accuracy"] = balanced_accuracy(y_true, y_pred)
    res["accuracy"] = float(np.mean(y_true == y_pred))
    res["confusion_matrix"] = confusion(y_true, y_pred).tolist()
    res["per_class"] = per_class_report(y_true, y_pred)
    res["pred_distribution"] = {int(c): int(np.sum(y_pred == c)) for c in CLASSES}
    res["true_distribution"] = {int(c): int(np.sum(y_true == c)) for c in CLASSES}
    return res
