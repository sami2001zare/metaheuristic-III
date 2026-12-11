"""Diversity diagnostics for ensemble members (round 4).

Why this exists
---------------
An ensemble can only beat its best member if the members make *different* mistakes.
This script measures, on real purged hold-out blocks:

* per-member score / AUC / F1 (each member on its own, same decision rule),
* pairwise probability correlation, prediction disagreement, both-wrong rate and
  complementarity (one right, the other wrong),
* how much of the ensemble gain is explained by the extra members.

It writes ``reports/ensemble_diversity.json`` and prints a compact table that goes
straight into ``docs/ROUND4.md``.

Usage
-----
    .venv/bin/python -u training/diagnose_ensemble.py --blocks 4 --stride 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import metrics                                    # noqa: E402
from training import core, data as datamod                    # noqa: E402
from training import evaluate as ev                           # noqa: E402
from training.ensembles import diversity, fit_members, soft_vote  # noqa: E402

REPORTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train_benchmark_1.csv")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--members", default="hgb,hgb_alt,logit,extra_light")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(REPORTS, "ensemble_diversity.json"))
    args = ap.parse_args(argv)

    t0 = time.time()
    ds = datamod.build_dataset(args.data)
    champ = json.load(open(os.path.join(REPORTS, "champion_columns.json"), encoding="utf-8"))
    cols = [ds.names.index(c) for c in champ["columns"]]
    X = np.array(ds.X[:, cols], order="C")
    blocks = ev.block_layout(len(ds), n_blocks=args.blocks, purge=args.purge)
    members = [m.strip() for m in args.members.split(",")]

    print(f"data: {len(ds)} rows, {len(cols)} champion columns; "
          f"{len(blocks)} blocks; members {members}", flush=True)

    per_block = []
    for b in blocks:
        tr = np.arange(0, b["train_end"])
        tr = ev.subset(tr, ds.labelled, args.stride)
        evp = np.arange(b["eval_start"], b["eval_end"])
        evp = evp[ds.labelled[evp]]
        probs = fit_members(X[tr], ds.y[tr], X[evp], members, champ["params"], seed=args.seed)
        y = ds.y[evp]
        d = diversity(probs, y, names=members)
        blend = {}
        for name, idx in (("hgb+logit", [0, 2]), ("hgb+hgb_alt", [0, 1]),
                          ("hgb+logit+extra_light", [0, 2, 3]), ("all", list(range(len(members))))):
            p = soft_vote(probs[idx])
            blend[name] = float(metrics.score_variants(y, core.decide(p, np.zeros(3)))["score_mean"])
        per_block.append({"block": int(b["eval_start"]), "n": int(len(y)),
                          "members": d["member_scores"], "pairs": d["pairs"], "blends": blend})
        print(f"  block {b['eval_start']:>5}: " +
              " ".join(f"{k} {v:.4f}" for k, v in d["member_scores"].items()), flush=True)

    # aggregate: mean over blocks of each statistic
    agg_members = {m: float(np.mean([pb["members"][m] for pb in per_block])) for m in members}
    agg_blends = {k: float(np.mean([pb["blends"][k] for pb in per_block]))
                  for k in per_block[0]["blends"]}
    pair_keys = [p["pair"] for p in per_block[0]["pairs"]]
    agg_pairs = []
    for key in pair_keys:
        rows = [next(p for p in pb["pairs"] if p["pair"] == key) for pb in per_block]
        agg_pairs.append({"pair": key,
                          **{f: float(np.mean([r[f] for r in rows]))
                             for f in ("prob_corr", "disagreement", "both_wrong",
                                       "complementarity")}})

    payload = {"blocks": len(blocks), "stride": args.stride, "purge": args.purge,
               "members": members, "member_scores": agg_members, "pair_stats": agg_pairs,
               "blend_scores": agg_blends, "per_block": per_block,
               "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("\n| member | score |  | blend | score |")
    print("|---|---|---|---|---|")
    left = sorted(agg_members.items(), key=lambda kv: -kv[1])
    right = sorted(agg_blends.items(), key=lambda kv: -kv[1])
    for i in range(max(len(left), len(right))):
        a = f"{left[i][0]} | {left[i][1]:.4f}" if i < len(left) else " | "
        c = f"{right[i][0]} | {right[i][1]:.4f}" if i < len(right) else " | "
        print(f"| {a} |  | {c} |")
    print("\n| pair | prob corr | disagreement | both wrong | complementarity |")
    print("|---|---|---|---|---|")
    for p in agg_pairs:
        print(f"| {p['pair']} | {p['prob_corr']:.3f} | {p['disagreement']:.3f} | "
              f"{p['both_wrong']:.3f} | {p['complementarity']:.3f} |")
    print(f"\nwrote {args.out} ({payload['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
