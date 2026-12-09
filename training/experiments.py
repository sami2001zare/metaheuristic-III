"""Benchmark experiments: baselines -> model zoo -> feature ablation -> imbalance.

Every run uses **purged walk-forward folds** on the training file (never a random
split, never the hold-out tail).  Results are appended to ``reports/experiments.jsonl``
and printed as a markdown table.

    python training/experiments.py baselines --data data/train_benchmark_1.csv
    python training/experiments.py models    --data data/train_benchmark_1.csv
    python training/experiments.py ablation  --data data/train_benchmark_1.csv
    python training/experiments.py imbalance --data data/train_benchmark_1.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import metrics, splits                      # noqa: E402
from training import core                               # noqa: E402
from training.data import REPO, build_dataset           # noqa: E402

REPORTS = os.path.join(REPO, "reports")


SEARCH_FRAC = 0.8          # rows used for search/validation; the tail is the hold-out


def get_folds(n_rows: int, purge: int, count: int, expanding: bool = True,
              search_frac: float = SEARCH_FRAC):
    """Purged walk-forward folds *inside* the search region [0, search_frac*n).

    Rows after that region are the final hold-out: they are never used for fitting,
    feature selection, hyper-parameter search or threshold tuning, only reported once
    by ``training/finalize.py``.
    """
    n_search = int(n_rows * search_frac)
    return splits.walk_forward(n_search, count=count, val_frac_total=0.4, purge=purge,
                               expanding=expanding, min_train=max(1500, n_search // 10))


def run_config(ds, folds, params, keep_fn=None, seed=0, n_jobs=2):
    """Average metrics over folds.  Unlabelled rows are dropped from train and eval."""
    fold_metrics = []
    for tr, ev in folds:
        tr = tr[ds.labelled[tr]]
        ev_kept = keep_fn(ev) if keep_fn else ev
        ev_kept = ev_kept[ds.labelled[ev_kept]]
        if len(tr) < 200 or len(ev_kept) < 30:
            continue
        met, _, _ = core.fold_train_eval(ds.X, ds.y, tr, ev_kept, params, seed=seed, n_jobs=n_jobs)
        fold_metrics.append(met)
    return fold_metrics


def log_result(name: str, kind: str, agg: dict, extra: dict | None = None) -> None:
    os.makedirs(REPORTS, exist_ok=True)
    rec = {"name": name, "kind": kind, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **agg, **(extra or {})}
    with open(os.path.join(REPORTS, "experiments.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------------
def cmd_baselines(ds, args):
    folds = get_folds(len(ds), args.purge, args.folds, not args.rolling)
    print(splits.describe_splits(folds), "\n")
    rows = []
    # 1. constant predictions
    for cls in (-1, 0, 1):
        fms = []
        for tr, ev in folds:
            evk = ev[ds.labelled[ev]]
            pred = np.full(len(evk), cls)
            fms.append(metrics.evaluate(ds.y[evk], pred))
        agg = core.aggregate(fms)
        log_result(f"constant_{cls}", "baseline", agg)
        rows.append([f"constant {cls}", *[f"{agg[k]:.4f}" for k in ("auc", "macro_f1", "score_mean", "mcc")]])
    # 2. majority class
    fms = []
    for tr, ev in folds:
        evk = ev[ds.labelled[ev]]
        vals, cnt = np.unique(ds.y[tr[ds.labelled[tr]]], return_counts=True)
        pred = np.full(len(evk), int(vals[np.argmax(cnt)]))
        fms.append(metrics.evaluate(ds.y[evk], pred))
    agg = core.aggregate(fms)
    log_result("majority", "baseline", agg)
    rows.append(["majority class", *[f"{agg[k]:.4f}" for k in ("auc", "macro_f1", "score_mean", "mcc")]])
    # 3. logistic regression (shippable, scaled)
    params = dict(core.DEFAULTS, model="logit", reg_lambda=1.0)
    agg = core.aggregate(run_config(ds, folds, params, seed=args.seed))
    log_result("logit", "baseline", agg)
    rows.append(["logistic regression", *[f"{agg[k]:.4f}" for k in ("auc", "macro_f1", "score_mean", "mcc")]])
    print(table(rows, ["model", "AUC", "Macro-F1", "score", "MCC"]))


# ---------------------------------------------------------------------------------
def cmd_models(ds, args):
    folds = get_folds(len(ds), args.purge, args.folds, not args.rolling)
    rows = []
    for model in core.SHIPPABLE_ZOO:
        params = dict(core.DEFAULTS, model=model)
        t0 = time.time()
        agg = core.aggregate(run_config(ds, folds, params, seed=args.seed))
        log_result(model, "zoo", agg, {"params": params, "seconds": time.time() - t0})
        rows.append([model, *[f"{agg[k]:.4f}" for k in ("auc", "macro_f1", "score_mean", "score_product", "mcc")],
                     f"{agg['score_mean_std']:.3f}", f"{time.time()-t0:.0f}s"])
    print(table(rows, ["model", "AUC", "Macro-F1", "score", "AUC*F1", "MCC", "score std", "time"]))


# ---------------------------------------------------------------------------------
FAMILY_SETS = {
    "raw only": {"raw"},
    "raw+lag": {"raw", "lag"},
    "raw+z": {"raw", "z"},
    "raw+mom": {"raw", "mom"},
    "raw+z+mom": {"raw", "z", "mom"},
    "raw+z+mom+lag": {"raw", "z", "mom", "lag"},
    "raw+z+mom+pos": {"raw", "z", "mom", "pos"},
    "everything": None,
}


def subset_columns(ds, families):
    if families is None:
        return np.arange(ds.X.shape[1])
    cols = []
    for fam in families:
        cols += ds.groups.get(f"fam:{fam}", [])
    cols += ds.groups.get("fam:xsec", [])
    if "calendar" in families:
        cols += ds.groups.get("fam:time", [])
    return np.array(sorted(set(cols)))


def cmd_ablation(ds, args):
    folds = get_folds(len(ds), args.purge, args.folds, not args.rolling)
    rows = []
    model = args.model
    for label, fams in FAMILY_SETS.items():
        if fams is not None and "calendar" not in fams:
            fams = set(fams)
        cols = subset_columns(ds, fams)
        ds_sub = type(ds)(df=ds.df, X=ds.X[:, cols], y=ds.y, labelled=ds.labelled,
                          names=[ds.names[i] for i in cols], groups=ds.groups)
        params = dict(core.DEFAULTS, model=model)
        agg = core.aggregate(run_config(ds_sub, folds, params, seed=args.seed))
        log_result(f"ablation_{label}", "ablation", agg, {"n_features": int(len(cols)), "model": model})
        rows.append([label, len(cols), *[f"{agg[k]:.4f}" for k in ("auc", "macro_f1", "score_mean")]])
    print(table(rows, ["feature set", "#feat", "AUC", "Macro-F1", "score"]))


# ---------------------------------------------------------------------------------
def cmd_imbalance(ds, args):
    """class weights / no weights / cost-sensitive thresholds on the same folds."""
    folds = get_folds(len(ds), args.purge, args.folds, not args.rolling)
    rows = []
    base = dict(core.DEFAULTS, model="rf")
    for label, mods in (("no balancing, argmax", {"balanced": False, "offsets": False}),
                        ("balanced weights, argmax", {"balanced": True, "offsets": False}),
                        ("balanced weights + tuned offsets", {"balanced": True, "offsets": True})):
        params = dict(base)
        fms = []
        for tr, ev in folds:
            trk, evk = tr[ds.labelled[tr]], ev[ds.labelled[ev]]
            if len(trk) < 200 or len(evk) < 30:
                continue
            met, _, _ = core.fold_train_eval(ds.X, ds.y, trk, evk, params, seed=args.seed,
                                             tune_offsets=mods["offsets"], balanced=mods["balanced"])
            fms.append(met)
        agg = core.aggregate(fms)
        log_result(f"imbalance_{label.replace(' ', '_')}", "imbalance", agg)
        rows.append([label, *[f"{agg[k]:.4f}" for k in ("auc", "macro_f1", "score_mean", "mcc")]])
    print(table(rows, ["variant", "AUC", "Macro-F1", "score", "MCC"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baselines", "models", "ablation", "imbalance"])
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--rolling", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="rf", choices=core.SHIPPABLE_ZOO)
    args = ap.parse_args(argv)

    ds = build_dataset(args.data)
    print(f"rows={len(ds)}  features={ds.X.shape[1]}  labelled={int(ds.labelled.sum())}  ")
    dist = {int(c): int((ds.y[ds.labelled] == c).sum()) for c in (-1, 0, 1)}
    print("class distribution:", dist, "\n")
    {"baselines": cmd_baselines, "models": cmd_models,
     "ablation": cmd_ablation, "imbalance": cmd_imbalance}[args.mode](ds, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
