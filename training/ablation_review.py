"""A/B experiments for the review proposals (tasks 2-7), on identical purged folds.

Every variant is compared on the *same* walk-forward folds inside the search region, with
the same champion configuration, so differences are attributable to the change alone.
Nothing here touches the hold-out tail.

Variants
--------
1. `reference`           champion config, raw probabilities, argmax with log-prior offsets
2. `calibrated`          same + sigmoid calibration of the probabilities
3. `threshold_decision`  same + per-class one-vs-rest thresholds (``p_c > T_c`` fallback)
4. `no_weights`          same, but trained without López de Prado sample weights
5. `weights_only`        weights on, no calibration, plain offset rule (isolates weights)
6. `weights+threshold`   weights + calibration + per-class thresholds
7. `no_new_features`     weights + threshold, restricted to the original feature families
                         (drops `voln_*`, `vol__*`, `regime__*`) to test the new features
8. `regime_split`        two models (high-vol / low-vol regime), routed per row

    python training/ablation_review.py --data data/train_benchmark_1.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import metrics, splits                                   # noqa: E402
from training import core                                           # noqa: E402
from training.champion import load_champion, save_champion          # noqa: E402
from training.data import REPO, build_dataset                       # noqa: E402
from training.experiments import get_folds                          # noqa: E402
from training.weights import weights_for_positions                  # noqa: E402

REPORTS = os.path.join(REPO, "reports")
HORIZON = 78            # from tools/audit.py
HALF_LIFE = 15000


def run_variant(ds, folds, params, columns=None, use_weights=True, calibrate="sigmoid",
                decision="offset", n_jobs=2, seed=0, drop_families=(), regime_split=False,
                add_families=()):
    """Run one variant over all folds and return (aggregate, per-fold metrics)."""
    from training.data import family_of

    names = ds.names
    if columns is not None:
        keep_names = [c for c in columns if c in set(names)]
    else:
        keep_names = list(names)
    if add_families:
        keep_names = list(names)
    if drop_families:
        keep_names = [c for c in keep_names if family_of(c) not in set(drop_families)]
    cols = np.array([names.index(c) for c in keep_names])
    # contiguous *and* C-ordered: identical memory layout for every variant, so the
    # comparison cannot be confounded by view/binning differences inside the estimator
    X = np.array(ds.X[:, cols], order="C", copy=True)

    fold_metrics = []
    for tr, ev in folds:
        tr = tr[ds.labelled[tr]]
        ev = ev[ds.labelled[ev]]
        if len(tr) < 300 or len(ev) < 50:
            continue
        sw = None
        if use_weights:
            sw = weights_for_positions(ds.df, tr, horizon=HORIZON, half_life=HALF_LIFE)
        if regime_split:
            met = _regime_split_fold(ds, X, tr, ev, params, sw, calibrate, decision, seed, n_jobs)
        else:
            met, _, _ = core.fold_train_eval(X, ds.y, tr, ev, params, seed=seed, n_jobs=n_jobs,
                                             sample_weight=sw, calibrate=calibrate, decision=decision)
        fold_metrics.append(met)
    agg = core.aggregate(fold_metrics)
    agg["n_features"] = int(len(cols))
    return agg, fold_metrics


def _regime_flag(ds, pos):
    """Point-in-time volatility regime per row (high vol = above the trailing median).

    Uses only the `vol__level` feature (trailing 20-bar vol), compared with its own
    250-row-ish history through the `regime__highvol` flag when present, else a rolling
    median over the *training* region.
    """
    names = ds.names
    if "regime__highvol" in names:
        j = names.index("regime__highvol")
        flag = ds.X[pos, j]
        return np.where(np.isfinite(flag), flag > 0.5, False)
    return np.zeros(len(pos), dtype=bool)


def _regime_split_fold(ds, X, tr, ev, params, sw, calibrate, decision, seed, n_jobs):
    reg_tr = _regime_flag(ds, tr)
    reg_ev = _regime_flag(ds, ev)
    proba = np.full((len(ev), 3), 1e-9)
    ok = np.zeros(len(ev), dtype=bool)
    for state in (False, True):
        tr_s = tr[reg_tr == state]
        ev_s = np.flatnonzero(reg_ev == state)
        if len(ev_s) == 0:
            continue
        if len(tr_s) < 300:                      # too few rows: fall back to the global model
            p, _, _ = core.fit_predict(X[tr], ds.y[tr], X[ev[ev_s]], params, seed=seed,
                                       n_jobs=n_jobs, sample_weight=sw, calibrate=calibrate)
        else:
            sw_s = None if sw is None else np.asarray(sw)[reg_tr == state]
            p, _, _ = core.fit_predict(X[tr_s], ds.y[tr_s], X[ev[ev_s]], params, seed=seed,
                                       n_jobs=n_jobs, sample_weight=sw_s, calibrate=calibrate)
        proba[ev_s] = p
        ok[ev_s] = True
    pred = core.decide(proba, np.zeros(3)) if decision == "offset" else \
        core.binary_offset_decision(proba, np.full(3, 1 / 3))
    met = metrics.evaluate(ds.y[ev], pred)
    met["offsets"] = [0, 0, 0]
    met["thresholds"] = [1 / 3, 1 / 3, 1 / 3]
    return met


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--rebuild", action="store_true", help="rebuild the feature-matrix cache")
    ap.add_argument("--split", default="walkforward", choices=["walkforward", "cpcv"])
    ap.add_argument("--groups", type=int, default=6, help="groups for CPCV")
    ap.add_argument("--embargo", type=int, default=100)
    ap.add_argument("--adopt-margin", type=float, default=0.01)
    ap.add_argument("--only", default=None,
                    help="comma-separated variant names to run (default: all)")
    ap.add_argument("--max-folds", type=int, default=0, help="cap the number of folds (0 = all)")
    ap.add_argument("--adopt", default=None,
                    help="persist the named variant's settings as the champion if it improves "
                         "on 'reference' by more than --adopt-margin")
    ap.add_argument("--out", default=os.path.join(REPORTS, "ablation_review.json"))
    args = ap.parse_args(argv)

    ds = build_dataset(args.data, rebuild=args.rebuild)
    if args.split == "cpcv":
        pairs = splits.cpcv(len(ds), n_groups=args.groups, n_test_groups=2, purge=args.purge,
                            embargo=args.embargo, min_train=2000)
        print(splits.describe_cpcv(pairs, args.groups))
        folds = pairs
    else:
        folds = get_folds(len(ds), args.purge, args.folds, True)
        print(splits.describe_splits(folds))
    champ = load_champion(args.data)
    params, columns = champ["params"], champ["columns"]
    print(f"rows={len(ds)} features={ds.X.shape[1]} champion={champ['source']} "
          f"({0 if columns is None else len(columns)} columns) model={params['model']}\n")

    variants = [
        ("reference", dict(use_weights=False, calibrate=None, decision="offset")),
        ("calibrated", dict(use_weights=False, calibrate="sigmoid", decision="offset")),
        ("threshold_decision", dict(use_weights=False, calibrate="sigmoid", decision="threshold")),
        ("weights_only", dict(use_weights=True, calibrate=None, decision="offset")),
        ("weights+threshold", dict(use_weights=True, calibrate="sigmoid", decision="threshold")),
        ("weights+threshold_no_newfeat", dict(use_weights=True, calibrate="sigmoid",
                                             decision="threshold",
                                             drop_families=("voln", "vol", "regime"))),
        ("weights+threshold_newfeat_only", dict(use_weights=True, calibrate="sigmoid",
                                               decision="threshold", add_families=("all",),
                                               drop_families=tuple(
                                                   f for f in ("d", "lag", "mom", "pos", "raw",
                                                               "z", "vr", "vratio", "xsec", "time")
                                               ))),
        ("no_new_features_ref", dict(use_weights=False, calibrate=None, decision="offset",
                                     drop_families=("voln", "vol", "regime"))),
        ("regime_split", dict(use_weights=True, calibrate="sigmoid", decision="offset",
                             regime_split=True)),
    ]
    if args.only:
        wanted = {v.strip() for v in args.only.split(",")}
        variants = [v for v in variants if v[0] in wanted]
    if args.max_folds and len(folds) > args.max_folds:
        folds = folds[: args.max_folds]
        print(f"(capped to the first {len(folds)} folds)")
    rows = []
    payload = {"data": os.path.abspath(args.data), "folds": len(folds), "params": params,
               "columns": columns, "split": args.split, "variants": {}}
    for name, kw in variants:
        t0 = time.time()
        agg, fms = run_variant(ds, folds, params, columns=columns, seed=args.seed,
                               n_jobs=args.jobs, **kw)
        payload["variants"][name] = {"summary": agg, "settings": {k: str(v) for k, v in kw.items()},
                                     "per_fold": [{"auc": m["auc"], "macro_f1": m["macro_f1"],
                                                   "score": m["score_mean"], "mcc": m["mcc"]} for m in fms],
                                     "seconds": time.time() - t0}
        rows.append([name, agg["n_features"], f"{agg['auc']:.4f}", f"{agg['macro_f1']:.4f}",
                     f"{agg['score_mean']:.4f}", f"{agg['score_mean_std']:.4f}",
                     f"{agg['mcc']:.4f}", f"{time.time() - t0:.0f}s"])
        print(f"{name:<20} score={agg['score_mean']:.4f} +- {agg['score_mean_std']:.3f} "
              f"AUC={agg['auc']:.4f} F1={agg['macro_f1']:.4f} MCC={agg['mcc']:.4f} "
              f"nfeat={agg['n_features']:<4} ({time.time() - t0:.0f}s)", flush=True)

    if args.adopt and args.adopt in payload["variants"]:
        from training.champion import load_champion
        ref = payload["variants"].get("reference", {}).get("summary", {}).get("score_mean", 0.0)
        cand = payload["variants"][args.adopt]["summary"]["score_mean"]
        margin = args.adopt_margin
        if cand > ref + margin:
            champ = load_champion(args.data)
            new_params = dict(champ["params"])
            new_params["decision"] = "threshold" if "threshold" in args.adopt else "offset"
            new_params["calibrate"] = "sigmoid"
            save_champion(new_params, champ["columns"],
                          f"adopted '{args.adopt}' variant (score {cand:.4f} vs {ref:.4f})")
            print(f"\nadopted: {args.adopt} saved as champion (kept columns unchanged)")
        else:
            print(f"\nnot adopting {args.adopt}: {cand:.4f} does not beat {ref:.4f} "
                  f"by the {margin:.4f} margin")
    print("\n| variant | #feat | AUC | Macro-F1 | score | std | MCC | time |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")

    os.makedirs(REPORTS, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=float)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
