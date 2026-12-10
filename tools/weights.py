"""Inspect the López de Prado sample weights on the training file.

    python tools/weights.py --data data/train_benchmark_1.csv --horizon 78
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.data import REPO, load_data          # noqa: E402
from training.weights import attribution, sample_weights, uniqueness, return_attribution, time_decay  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--horizon", type=int, default=78, help="label span (see tools/audit.py)")
    ap.add_argument("--half-life", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(REPO, "reports", "weights.json"))
    args = ap.parse_args(argv)

    df = load_data(args.data)
    labelled = df["label"].notna().to_numpy()
    n = len(df)
    hl = args.half_life or max(1000, n // 4)

    u = uniqueness(n, args.horizon, labelled)
    a = return_attribution(__import__("training.weights", fromlist=["_price_proxy"])._price_proxy(df),
                           args.horizon, labelled)
    d = time_decay(n, labelled, hl)
    W = sample_weights(df, labelled, args.horizon, hl)

    def s(x, name):
        xs = x[np.isfinite(x)]
        return {"name": name, "mean": float(xs.mean()), "min": float(xs.min()), "max": float(xs.max()),
                "p5": float(np.percentile(xs, 5)), "p50": float(np.percentile(xs, 50)),
                "p95": float(np.percentile(xs, 95)),
                "corr_with_label": float(np.corrcoef(xs, df["label"].to_numpy()[np.isfinite(x)])[0, 1])
                if np.std(xs) > 0 else 0.0}

    res = {
        "data": os.path.abspath(args.data), "rows": n, "horizon": args.horizon, "half_life": hl,
        "components": [s(u, "uniqueness"), s(a, "attribution"), s(d, "time_decay"), s(W, "combined")],
        "diagnostics": attribution(df, labelled, args.horizon, hl),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)

    print(f"rows={n}  horizon={args.horizon}  half_life={hl}")
    for c in res["components"]:
        print(f"  {c['name']:<13} mean={c['mean']:.3f} p5={c['p5']:.3f} p50={c['p50']:.3f} "
              f"p95={c['p95']:.3f} max={c['max']:.2f}  corr(label)={c['corr_with_label']:+.3f}")
    print(f"  corr(label, future move) = {res['diagnostics']['corr']['corr_label_future_move']:+.3f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
