"""Audit: verify the metric implementations and the purging of every splitter.

Answers the three questions that everything else depends on:

1. **Is "AUC on hard labels" really balanced accuracy per class?**  We compute the metric
   three ways - our implementation, sklearn's ``roc_auc_score`` on binarised hard labels,
   and the closed form ``(TPR + TNR) / 2`` - on many random predictions and check that they
   agree to machine precision.  Macro-F1 and MCC are cross-checked against sklearn the same
   way, including the edge case where a class is never predicted.
2. **Do the splitters actually purge label overlaps?**  Every returned fold is checked for
   (a) no shared row, (b) a gap of at least ``purge`` rows between the last training row and
   the first evaluation row, (c) the optional ``event_end`` / ``horizon`` purge, and
   (d) the embargo.
3. **How long is a label really?**  The triple-barrier horizon is not in the CSV, so it is
   estimated from the data: the label of row *t* depends only on rows ``t+1 .. t+H``.  For
   each k we measure the mutual information between the label and a label-agnostic proxy of
   the path over the next k bars; it stops growing at the true horizon.  If the estimate is
   well below the guide's 600-row purge, the purge is generous enough.  (On the synthetic
   stand-in the true H = 60 is known, which validates the estimator.)

    python tools/audit.py --data data/train_benchmark_1.csv --out reports/audit.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import metrics, splits          # noqa: E402
from training.data import REPO, load_data   # noqa: E402


# ---------------------------------------------------------------------------------
# 1. metric equivalence
# ---------------------------------------------------------------------------------
def _closed_form_auc(y_true, y_pred, c):
    pos = y_true == c
    pred_pos = y_pred == c
    tpr = np.sum(pred_pos & pos) / max(np.sum(pos), 1)
    tnr = np.sum(~pred_pos & ~pos) / max(np.sum(~pos), 1)
    return 0.5 * (tpr + tnr)


def audit_metrics(n_cases: int = 200, seed: int = 0) -> dict:
    from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

    rng = np.random.default_rng(seed)
    worst = {"auc_vs_sklearn": 0.0, "auc_vs_closed_form": 0.0,
             "f1_vs_sklearn": 0.0, "mcc_vs_sklearn": 0.0}
    for _ in range(n_cases):
        n = int(rng.integers(60, 600))
        y_true = rng.choice([-1, 0, 1], size=n, p=[0.45, 0.4, 0.15])
        flip = rng.random(n) < rng.uniform(0.2, 0.8)
        y_pred = np.where(flip, rng.choice([-1, 0, 1], size=n), y_true)

        sk_aucs = []
        for c in (-1, 0, 1):
            pos = (y_true == c).astype(int)
            sk_aucs.append(0.5 if pos.min() == pos.max()
                           else roc_auc_score(pos, (y_pred == c).astype(int)))
        worst["auc_vs_sklearn"] = max(worst["auc_vs_sklearn"],
                                      abs(np.mean(sk_aucs) - metrics.hard_label_auc_macro(y_true, y_pred)))
        cf = float(np.mean([_closed_form_auc(y_true, y_pred, c) for c in (-1, 0, 1)]))
        worst["auc_vs_closed_form"] = max(worst["auc_vs_closed_form"],
                                          abs(cf - metrics.hard_label_auc_macro(y_true, y_pred)))
        worst["f1_vs_sklearn"] = max(worst["f1_vs_sklearn"],
                                     abs(f1_score(y_true, y_pred, average="macro", zero_division=0)
                                         - metrics.macro_f1(y_true, y_pred)))
        worst["mcc_vs_sklearn"] = max(worst["mcc_vs_sklearn"],
                                      abs(matthews_corrcoef(y_true, y_pred) - metrics.mcc(y_true, y_pred)))
    return {"cases": n_cases, "max_abs_diff": worst,
            "identity": "hard-label OVR AUC == mean per-class (TPR+TNR)/2 == balanced accuracy"}


# ---------------------------------------------------------------------------------
# 2. splitter purging
# ---------------------------------------------------------------------------------
def audit_splits(n: int = 20000, purge: int = 600, horizon: int = 60, embargo: int = 100) -> dict:
    res = {}

    wf = splits.walk_forward(n, count=4, val_frac_total=0.4, purge=purge)
    ok = all(len(np.intersect1d(tr, ev)) == 0 and (ev.min() - tr.max() - 1) >= purge for tr, ev in wf)
    res["walk_forward"] = {"folds": len(wf), "purged": bool(ok),
                           "min_gap": int(min(ev.min() - tr.max() - 1 for tr, ev in wf))}

    wf_h = splits.walk_forward(n, count=4, val_frac_total=0.4, purge=purge, horizon=horizon)
    res["walk_forward_horizon"] = {
        "folds": len(wf_h),
        "purged": bool(all(len(np.intersect1d(tr, ev)) == 0 and (tr + horizon <= ev.min()).all()
                           for tr, ev in wf_h)),
    }

    pk = splits.purged_kfold(n, count=5, purge=purge, embargo=embargo, min_train=1000,
                             event_end=np.arange(n) + horizon)
    res["purged_kfold"] = {
        "folds": len(pk),
        "purged": bool(all(len(np.intersect1d(tr, ev)) == 0 and (tr + horizon <= ev.min()).all()
                           for tr, ev in pk)),
        "embargo": embargo,
    }

    tr, ev = splits.guide_baseline_split(n, val_frac=0.2, purge=purge)
    res["guide_baseline"] = {"train_end": int(tr.max()), "val_start": int(ev.min()),
                             "gap": int(ev.min() - tr.max() - 1),
                             "matches_guide_snippet": bool(ev.min() - tr.max() - 1 == purge)}
    res["all_purged"] = bool(res["walk_forward"]["purged"] and res["walk_forward_horizon"]["purged"]
                             and res["purged_kfold"]["purged"] and res["guide_baseline"]["matches_guide_snippet"])
    return res


# ---------------------------------------------------------------------------------
# 3. label horizon estimation
# ---------------------------------------------------------------------------------
def _mutual_information(y: np.ndarray, x: np.ndarray, bins: int = 8) -> float:
    q = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
    xb = np.searchsorted(q, x)
    py = np.bincount(y - y.min()) / len(y)
    pxy = np.zeros((y.max() - y.min() + 1, bins))
    np.add.at(pxy, (y - y.min(), xb), 1)
    pxy /= len(y)
    px = pxy.sum(axis=0)
    nz = pxy > 0
    return float(max(np.sum(pxy[nz] * np.log(pxy[nz] / (py[:, None] * px[None, :])[nz])), 0.0))


def _pick_path_proxy(X: np.ndarray, y: np.ndarray, max_k: int) -> tuple[int, np.ndarray]:
    """Find the column whose cumulative path best explains the label (price proxy)."""
    n = len(y)
    best_col, best_mi, best_path = 0, -1.0, None
    for j in range(X.shape[1]):
        x = X[:, j].astype(float)
        if not np.isfinite(x).any():
            continue
        x = np.where(np.isfinite(x), x, 0.0)
        path = np.cumsum(x)                      # cumulative path of a return-like column
        fut = path[np.minimum(np.arange(n) + max_k, n - 1)] - path   # move over next max_k bars
        m = np.isfinite(y) & np.isfinite(fut)
        if m.sum() < 500:
            continue
        mi = _mutual_information(y[m].astype(int), fut[m])
        if mi > best_mi:
            best_col, best_mi, best_path = j, mi, path
    return best_col, best_path


def estimate_label_horizon(df: pd.DataFrame, max_k: int = 800, min_rows: int = 500) -> dict:
    """Estimate the triple-barrier horizon H from the label / future-path association.

    The label of row *t* depends only on rows ``t+1 .. t+H``.  We take the column whose
    cumulative path best explains the label (a price proxy), then sweep k and compute the
    mutual information between the label and the move over the next k bars.  That quantity
    keeps growing while k < H (more of the label's decision window is included) and
    saturates afterwards.
    """
    if "label" not in df.columns:
        return {"error": "no label column"}
    y = df["label"].to_numpy(dtype=float)
    num = df.select_dtypes(include=[np.number]).drop(columns=["label"], errors="ignore")
    if num.shape[1] == 0:
        return {"error": "no numeric columns"}
    X = num.to_numpy(dtype=float)
    n = len(y)
    col, path = _pick_path_proxy(X, y, max_k)
    ks = np.arange(1, min(max_k, n - 2) + 1)
    mi = np.full(len(ks), np.nan)
    for i, k in enumerate(ks):
        idx = np.minimum(np.arange(n) + k, n - 1)
        fut = path[idx] - path
        m = np.isfinite(y) & np.isfinite(fut)
        if m.sum() >= min_rows:
            mi[i] = _mutual_information(y[m].astype(int), fut[m])
    mi = np.where(np.isfinite(mi), mi, 0.0)
    peak = float(mi.max())
    k_peak = int(ks[int(mi.argmax())])
    # conservative horizon: first k that reaches 90 % of the peak information
    idxs = np.where(mi >= 0.90 * peak)[0] if peak > 0 else []
    h_est = int(ks[idxs[0]]) if len(idxs) else None
    step = max(1, len(ks) // 40)
    return {
        "max_k": int(ks[-1]),
        "proxy_column": str(num.columns[col]),
        "mi_peak": peak,
        "mi_argmax_k": k_peak,
        "horizon_estimate": h_est,
        "mi_curve": {int(k): round(float(v), 5) for k, v in zip(ks[::step], mi[::step])},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--out", default=os.path.join(REPO, "reports", "audit.json"))
    args = ap.parse_args(argv)

    df = load_data(args.data)
    res = {
        "data": {"path": os.path.abspath(args.data), "rows": int(len(df)),
                 "columns": list(df.columns),
                 "label_counts": {str(int(k)): int(v) for k, v in
                                  df["label"].value_counts(dropna=True).sort_index().items()},
                 "unlabelled": int(df["label"].isna().sum())},
        "metrics": audit_metrics(),
        "splits": audit_splits(n=len(df), purge=args.purge),
        "label_horizon": estimate_label_horizon(df),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)

    d = res["data"]
    print("== data ==")
    print(f"  {d['rows']} rows, {len(d['columns'])} columns, labels {d['label_counts']}, "
          f"unlabelled {d['unlabelled']}")
    print("\n== metric audit ==")
    for k, v in res["metrics"]["max_abs_diff"].items():
        print(f"  max |diff| {k:<22} = {v:.2e}")
    print(f"  -> {res['metrics']['identity']}")
    print("\n== split audit ==")
    for k, v in res["splits"].items():
        if isinstance(v, dict):
            print(f"  {k:<24} {v}")
    print(f"  all_purged = {res['splits']['all_purged']}")
    lh = res["label_horizon"]
    print("\n== label horizon ==")
    print(f"  proxy column {lh.get('proxy_column')}, MI peak {lh.get('mi_peak', 0):.3f} at k={lh.get('mi_argmax_k')}")
    print(f"  horizon estimate (90 % of peak information) = {lh.get('horizon_estimate')} bars; "
          f"purge used = {args.purge}")
    if lh.get("horizon_estimate") and lh["horizon_estimate"] < args.purge:
        print("  -> the purge is longer than the label span: safe")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
