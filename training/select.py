"""Head-to-head re-evaluation of search candidates at full strength.

The GA evaluates genomes cheaply (subsampled rows, half-size ensembles) because it needs
hundreds of fits.  The handful of survivors are therefore re-scored here with *full*
settings on the same purged walk-forward folds, so the final pick is not made on a noisy
proxy.  Candidates:

* the EA champion and every Pareto member from ``reports/ea_run.json``
* the best genome found by the random-search control (same budget)
* optionally a reference configuration (``--reference logit``)

Still inside the search region: the hold-out tail is not touched.

    python training/select.py --ea-json reports/ea_run.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import splits                        # noqa: E402
from training import core                        # noqa: E402
from training.data import REPO, build_dataset    # noqa: E402
from training.ea import Evaluator, switches_of   # noqa: E402
from training.experiments import get_folds       # noqa: E402

REPORTS = os.path.join(REPO, "reports")


def candidate_row(name, res):
    return {
        "name": name,
        "fitness": res["fitness"],
        "score_mean": res["score_mean"],
        "score_mean_std": res.get("score_mean_std", float("nan")),
        "auc": res["auc"],
        "macro_f1": res["macro_f1"],
        "mcc": res["mcc"],
        "n_features": res["n_features"],
        "params": res["params"],
        "mask": None if res.get("mask") is None else np.asarray(res["mask"]).tolist(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--ea-json", default=os.path.join(REPORTS, "ea_run.json"))
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0, help="0 = use all training rows")
    ap.add_argument("--light", type=float, default=1.0)
    ap.add_argument("--reference", default="logit", help="extra reference model on all features")
    ap.add_argument("--out", default=os.path.join(REPORTS, "selection.json"))
    args = ap.parse_args(argv)

    ds = build_dataset(args.data)
    folds = get_folds(len(ds), args.purge, args.folds, True)
    print(splits.describe_splits(folds), "\n")

    with open(args.ea_json, "r", encoding="utf-8") as fh:
        ea = json.load(fh)
    switches = switches_of(ds)
    ev = Evaluator(ds, folds, seed=args.seed, light=args.light, max_rows=args.max_rows or 10 ** 9)

    candidates = [("ea_champion", ea["ea"]["champion"])]
    for i, p in enumerate(sorted(ea["ea"]["pareto"], key=lambda r: -r["fitness"])):
        if p.get("mask") is not None and p is not ea["ea"]["champion"]:
            candidates.append((f"ea_pareto_{i}", p))
    ctrl = ea.get("control", {}).get("best")
    if ctrl and ctrl.get("mask") is not None:
        candidates.append(("random_best", ctrl))

    rows = []
    print(f"re-evaluating {len(candidates)} candidates with light={args.light}, "
          f"rows={'all' if not args.max_rows else args.max_rows}\n")
    for name, cand in candidates:
        mask = np.asarray(cand["mask"], dtype=bool)
        params = {**core.DEFAULTS, **cand["params"]}
        res = ev.evaluate(mask, params)
        res["mask"] = mask
        rows.append(candidate_row(name, res))
        print(f"{name:<16} score={res['score_mean']:.4f} +- {res.get('score_mean_std', 0):.3f} "
              f"fitness={res['fitness']:.4f} nfeat={res['n_features']:>3} model={params['model']}")

    if args.reference:
        mask = np.ones(len(switches), dtype=bool)
        params = {**core.DEFAULTS, "model": args.reference}
        res = ev.evaluate(mask, params)
        res["mask"] = mask
        rows.append(candidate_row(f"reference_{args.reference}_allfeat", res))
        print(f"{'reference':<16} score={res['score_mean']:.4f} +- {res.get('score_mean_std', 0):.3f} "
              f"fitness={res['fitness']:.4f} nfeat={res['n_features']:>3} model={params['model']}")

    # winner: highest re-scored mean score, tie-break -> fewer features
    best = max(rows, key=lambda r: (round(r["score_mean"], 4), -r["n_features"]))
    print(f"\nwinner: {best['name']} (score {best['score_mean']:.4f}, {best['n_features']} features, "
          f"model {best['params']['model']})")

    out = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "candidates": rows,
        "winner": best,
        "switches": switches,
        "folds": [[int(t[0]), int(t[-1]), int(e[0]), int(e[-1])] for t, e in folds],
    }
    os.makedirs(REPORTS, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
