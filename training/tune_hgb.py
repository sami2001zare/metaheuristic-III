"""Hyper-parameter search for the fixed model/feature set (decoupled from the GA).

The review's point: the GA did feature selection *and* hyper-parameter selection in one
mixed genome, which is a hard search. Once the feature set is fixed, a small, targeted
search over the parameters that actually matter for histogram GBDT is cheap - and it is
scored with the **same purged block protocol** as ``training/evaluate.py``, so its winner
can be compared to everything else with the same statistics.

Space (deliberately small: learning rate x capacity x regularisation, 24 candidates):
    learning_rate  0.03 / 0.06 / 0.10 / 0.20
    max_leaf_nodes 15 / 31 / 63
    min_samples_leaf 20 / 60
    l2_regularization 0.0 / 1.0

    python training/tune_hgb.py --blocks 6 --stride 4 --out reports/hgb_tuning.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import core, variants                      # noqa: E402
from training.champion import load_champion              # noqa: E402
from training.data import REPO, build_dataset            # noqa: E402
from training.evaluate import (block_layout, holm, paired_stats,  # noqa: E402
                               run_variant)

REPORTS = os.path.join(REPO, "reports")


def grid(points: int | None = None) -> list:
    space = list(itertools.product([0.03, 0.06, 0.10, 0.20], [15, 31, 63], [20, 60], [0.0, 1.0]))
    if points:
        step = max(1, len(space) // points)
        space = space[::step][:points]
    return [{"learning_rate": lr, "max_leaf_nodes": leaves, "min_leaf": leaf,
             "reg_lambda": l2, "max_depth": 12, "n_estimators": int(np.clip(round(0.4 / lr), 60, 600))}
            for lr, leaves, leaf, l2 in space]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--points", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--columns", default="with_new",
                    choices=["champion", "with_new", "all"],
                    help="feature set: champion 60 / champion + new families / all")
    ap.add_argument("--out", default=os.path.join(REPORTS, "hgb_tuning.json"))
    args = ap.parse_args(argv)

    ds = build_dataset(args.data)
    champ = load_champion(args.data)
    champion_columns = champ["columns"] or list(ds.names)
    if args.columns == "with_new":
        v = variants.get("with_new_families", ds, champion_columns)
        columns = v["columns"]
    elif args.columns == "all":
        columns = list(ds.names)
    else:
        columns = champion_columns
    cols = [ds.names.index(c) for c in columns]
    blocks = block_layout(len(ds), args.blocks, args.purge)
    print(f"columns: {args.columns} ({len(columns)}), blocks {len(blocks)}, stride {args.stride}")

    ref_params = {**core.DEFAULTS, **champ["params"]}
    base_variant = {"name": "champion_params", "decision": "offset", "calibrate": None,
                    "weights": "none"}
    t0 = time.time()
    base = run_variant(ds, cols, ref_params, base_variant, blocks, seed=args.seed, stride=args.stride)
    base_scores = np.array([m["score_mean"] for m in base["per_block"]])
    print(f"reference params: score {base_scores.mean():.4f} +- {base_scores.std(ddof=1):.4f}")

    results = []
    for i, p in enumerate(grid(args.points)):
        params = {**ref_params, **p}
        out = run_variant(ds, cols, params, base_variant, blocks, seed=args.seed, stride=args.stride)
        s = np.array([m["score_mean"] for m in out["per_block"]])
        results.append({"params": p, "score_mean": float(s.mean()),
                        "score_std": float(s.std(ddof=1)), "scores": s.tolist()})
        print(f"  [{i + 1:>2}] lr={p['learning_rate']:<5} leaves={p['max_leaf_nodes']:<3} "
              f"leaf={p['min_leaf']:<3} l2={p['reg_lambda']:<4} n={p['n_estimators']:<4} "
              f"-> {s.mean():.4f} +- {s.std(ddof=1):.4f}", flush=True)

    best = max(results, key=lambda r: r["score_mean"])
    pvals = {str(i): paired_stats(np.array(r["scores"]), base_scores,
                                  n_boot=2000, seed=args.seed).get("t_p")
             for i, r in enumerate(results)}
    adj = holm(pvals)
    payload = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "columns": args.columns, "n_columns": len(columns), "blocks": len(blocks),
        "stride": args.stride,
        "reference": {"params": ref_params, "score_mean": float(base_scores.mean()),
                      "score_std": float(base_scores.std(ddof=1)), "scores": base_scores.tolist()},
        "results": results,
        "best": best,
        "best_vs_reference": paired_stats(np.array(best["scores"]), base_scores,
                                          n_boot=2000, seed=args.seed),
        "best_p_holm": adj.get(str(results.index(best))),
        "seconds": time.time() - t0,
    }
    os.makedirs(REPORTS, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=float)

    print(f"\nbest: {best['params']} -> {best['score_mean']:.4f} +- {best['score_std']:.4f} "
          f"(reference {base_scores.mean():.4f})")
    st = payload["best_vs_reference"]
    print(f"delta {st['mean_diff']:+.4f} CI [{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] "
          f"p={st.get('t_p', float('nan')):.3f} holm={payload['best_p_holm']:.3f} "
          f"win rate {st['win_rate']:.2f}")
    print(f"wrote {args.out} ({payload['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
