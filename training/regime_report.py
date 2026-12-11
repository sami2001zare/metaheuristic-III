"""Regime-conditional evaluation of the shipped package (round 5).

A model that is mediocre everywhere and a model that is strong in one regime and flat elsewhere
can have the same average score; only the second one is actionable.  This script slices the
hold-out tail (never used for fitting) by a handful of *exogenous* regimes and reports the four
leaderboard metrics plus coverage per slice:

* **volatility** — trailing 20-bar realised range, split at its own hold-out tertiles;
* **trend** — trailing 60-bar return sign;
* **class balance** — per true label (a diagnostic, not a regime);
* **time of day** — the session quarter (the synthetic file has one session; a real file may have
  several, which is exactly why this is reported).

Slices are computed from the feature matrix that the model already receives, so nothing here
can leak: the regime label of a row depends only on that row's past.

    .venv/bin/python training/regime_report.py --data data/train_benchmark_1.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import data as datamod            # noqa: E402
from training.metrics_ext import metric_bundle   # noqa: E402

REPORTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")


def _quantile_split(values: np.ndarray, n: int = 3) -> list:
    qs = np.nanquantile(values, np.linspace(0, 1, n + 1)[1:-1])
    return [np.digitize(values, qs)]


def build_regimes(ds, positions: np.ndarray) -> dict:
    """Regime labels for the given row positions, derived from feature columns only."""
    names = list(ds.names)

    def col(name):
        return ds.X[positions, names.index(name)] if name in names else None

    out = {}
    vol = col("vol_20__raw")
    if vol is not None:
        cut = np.nanquantile(vol, [1 / 3, 2 / 3])
        out["vol"] = np.digitize(np.nan_to_num(vol, nan=np.nanmedian(vol)), cut)
    trend = col("ret_12__raw")
    if trend is not None:
        out["trend"] = (np.nan_to_num(trend) > 0).astype(int)
    tod = col("time__tod_sin")
    if tod is not None:
        cut = np.nanquantile(tod, [1 / 3, 2 / 3])
        out["session"] = np.digitize(np.nan_to_num(tod), cut)
    out["label"] = ds.y[positions]        # diagnostic: metrics per true class
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train_benchmark_1.csv")
    ap.add_argument("--start", type=int, default=48000, help="first hold-out row")
    ap.add_argument("--out", default=os.path.join(REPORTS, "regime_report.json"))
    args = ap.parse_args(argv)

    import joblib

    ds = datamod.build_dataset(args.data)
    pkg = os.path.join(os.path.dirname(REPORTS), "submission", "package")
    cfg_path = os.path.join(pkg, "artifacts", "features.json")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    cols = [ds.names.index(c) for c in cfg["selected"]]
    pos = np.arange(args.start, len(ds))
    pos = pos[ds.labelled[pos]]
    X = np.where(np.isfinite(ds.X[np.ix_(pos, cols)]), ds.X[np.ix_(pos, cols)], cfg["fill"])
    est = joblib.load(os.path.join(pkg, "artifacts", cfg.get("model_file", "model.joblib")))
    raw = est.predict_proba(X.astype(np.float32))
    proba = np.full((len(X), 3), 1e-9)
    for k, c in enumerate(est.classes_):
        proba[:, int(np.searchsorted([-1, 0, 1], int(c)))] = np.maximum(raw[:, k], 1e-9)
    pred = np.asarray([-1, 0, 1])[(np.log(proba) + np.asarray(cfg["offsets"])).argmax(axis=1)]
    y = ds.y[pos]

    rep = {"rows": int(len(y)), "overall": metric_bundle(y, pred, proba),
           "coverage": float(np.mean(pred != 0)), "slices": {}}
    regimes = build_regimes(ds, pos)
    for rname, labels in regimes.items():
        rep["slices"][rname] = {}
        for v in np.unique(labels):
            m = labels == v
            if m.sum() < 200:
                continue
            if rname == "label":
                # conditioning on the *truth* makes AUC and MCC meaningless (one class only);
                # report recall / precision of that class instead
                k = int(np.searchsorted([-1, 0, 1], int(v)))
                tp = float(np.mean(pred[m] == v))
                rep["slices"][rname][str(int(v))] = {
                    "n": int(m.sum()), "share": float(m.mean()),
                    "recall": tp,
                    "precision": float(np.mean(y[pred == v] == v)) if (pred == v).any() else 0.0,
                    "mean_p_correct": float(np.mean(proba[m, k])),
                }
                continue
            rep["slices"][rname][str(int(v))] = {
                "n": int(m.sum()),
                "share": float(m.mean()),
                **metric_bundle(y[m], pred[m], proba[m]),
                "coverage": float(np.mean(pred[m] != 0)),
            }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)

    o = rep["overall"]
    print(f"hold-out rows {rep['rows']}: score(hard-AUC) {o['score_hard_auc']:.4f}, "
          f"score(prob-AUC) {o['score_prob_auc']:.4f}, AUC prob {o['auc_prob']:.4f}, "
          f"F1 {o['macro_f1']:.4f}, MCC {o['mcc']:.4f}, coverage {rep['coverage']:.2f}\n")
    for rname, slices in rep["slices"].items():
        print(f"  {rname}:")
        for k, s in slices.items():
            if rname == "label":
                print(f"    {k:>6s}  n={s['n']:6d}  recall {s['recall']:.3f}  "
                      f"precision {s['precision']:.3f}  mean p {s['mean_p_correct']:.3f}")
                continue
            print(f"    {k:>6s}  n={s['n']:6d}  score {s['score_hard_auc']:.4f}  "
                  f"AUCp {s['auc_prob']:.4f}  F1 {s['macro_f1']:.4f}  MCC {s['mcc']:.4f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
