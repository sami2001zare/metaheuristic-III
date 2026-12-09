"""Run the evolutionary hyper-parameter/feature search and its random-search control.

    python training/optimize.py --data data/train_benchmark_1.csv --pop 16 --gens 6
    python training/optimize.py --control-only --evals 112

Outputs
-------
* ``reports/ea_run.json``       champion genome, Pareto front, per-generation log
* ``reports/ea_convergence.png`` best/mean fitness per generation (and the control)
* console table comparing EA vs random search at equal budget

Folds used for fitness are **purged walk-forward** folds over the training file only.
The final hold-out block is never touched here (see ``training/finalize.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import splits                      # noqa: E402
from training import core                      # noqa: E402
from training.data import REPO, build_dataset   # noqa: E402
from training.ea import Evaluator, NSGA2, RandomSearchControl, switches_of  # noqa: E402
from training.experiments import get_folds      # noqa: E402

REPORTS = os.path.join(REPO, "reports")


def plot_convergence(path: str, ea_log: list, ctrl_log: list, ga_history: list, ctrl_history: list) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"[plot] matplotlib unavailable ({exc}); skipping convergence plot")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    if ga_history:
        x = [h["call"] for h in ga_history]
        y = [h["fitness"] for h in ga_history]
        best = np.maximum.accumulate(y)
        ax.plot(x, y, ".", alpha=0.35, label="NSGA-II individuals")
        ax.plot(x, best, "-", label="NSGA-II running best")
    if ctrl_history:
        xc = [h["call"] for h in ctrl_history[: len(ga_history) or None]]
        yc = [h["fitness"] for h in ctrl_history[: len(ga_history) or None]]
        ax.plot(xc, np.maximum.accumulate(yc), "--", label="random search running best")
    ax.set_xlabel("model fits (evaluation budget)")
    ax.set_ylabel("fitness = walk-forward score - parsimony penalty")
    ax.set_title("Evolutionary search vs random search")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    if ga_history:
        ax.scatter([h["n_features"] for h in ga_history], [h["fitness"] for h in ga_history],
                   s=12, alpha=0.5, label="NSGA-II")
    if ctrl_history:
        ax.scatter([h["n_features"] for h in ctrl_history], [h["fitness"] for h in ctrl_history],
                   s=12, alpha=0.5, marker="x", label="random")
    ax.set_xlabel("number of features (complexity)")
    ax.set_ylabel("fitness")
    ax.set_title("Accuracy / complexity trade-off")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    print(f"[plot] wrote {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--pop", type=int, default=14)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--crossover", type=float, default=0.7)
    ap.add_argument("--mutation", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--max-rows", type=int, default=15000, help="training rows per fitness fold")
    ap.add_argument("--light", type=float, default=0.5, help="ensemble size factor during search")
    ap.add_argument("--models", default=",".join(core.SEARCH_ZOO))
    ap.add_argument("--control-only", action="store_true")
    ap.add_argument("--evals", type=int, default=None, help="control budget (default: matching EA calls)")
    ap.add_argument("--out", default=os.path.join(REPORTS, "ea_run.json"))
    args = ap.parse_args(argv)

    ds = build_dataset(args.data)
    folds = get_folds(len(ds), args.purge, args.folds, True)
    print(splits.describe_splits(folds), "\n")
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    t_start = time.time()
    ea_out, ctrl_out = None, None

    if not args.control_only:
        ev = Evaluator(ds, folds, seed=args.seed, light=args.light, max_rows=args.max_rows)
        ga = NSGA2(ev, pop_size=args.pop, generations=args.gens, seed=args.seed,
                   crossover=args.crossover, mutation=args.mutation, models=models)
        print(f"NSGA-II: population {args.pop}, generations {args.gens}, "
              f"max {args.pop * (args.gens + 1)} fits, switches {len(ev.switches)}")
        ea_out = ga.run()
        print(f"\nEA champion: score={ea_out['champion']['score_mean']:.4f} "
              f"fitness={ea_out['champion']['fitness']:.4f} "
              f"nfeat={ea_out['champion']['n_features']} model={ea_out['champion']['params']['model']}")

    # control with the same number of fits
    budget = args.evals or (ea_out["calls"] if ea_out else 100)
    ev2 = Evaluator(ds, folds, seed=args.seed, light=args.light, max_rows=args.max_rows,
                    verbose=ea_out is None)
    ctrl = RandomSearchControl(ev2, n_evals=budget, seed=args.seed, models=models, verbose=ea_out is None)
    print(f"\nrandom search control: {budget} fits")
    ctrl_out = ctrl.run()
    print(f"control best: score={ctrl_out['best']['score_mean']:.4f} "
          f"fitness={ctrl_out['best']['fitness']:.4f} nfeat={ctrl_out['best']['n_features']}")

    result = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": os.path.abspath(args.data),
        "settings": vars(args) | {"models": models},
        "switches": switches_of(ds),
        "ea": None if ea_out is None else {
            "champion": {k: v for k, v in ea_out["champion"].items() if k not in ("params", "mask")} | {
                "params": ea_out["champion"]["params"],
                "mask": None if ea_out["champion_mask"] is None else ea_out["champion_mask"].tolist()},
            "pareto": [{k: v for k, v in r.items() if k not in ("params", "mask")} | {
                "params": r["params"],
                "mask": None if r.get("mask") is None else np.asarray(r["mask"]).tolist()}
                for r in ea_out["pareto"]],
            "log": ea_out["log"],
            "history": [{k: v for k, v in h.items()} for h in ea_out["history"]],
            "calls": ea_out["calls"],
            "seconds": ea_out["seconds"],
        },
        "control": {
            "best": {k: v for k, v in ctrl_out["best"].items() if k not in ("params", "mask")} | {
                "params": ctrl_out["best"]["params"],
                "mask": None if ctrl_out["best"].get("mask") is None else np.asarray(ctrl_out["best"]["mask"]).tolist()},
            "log": ctrl_out["log"],
            "history": ctrl_out["history"],
            "calls": ctrl_out["calls"],
            "seconds": ctrl_out["seconds"],
        },
    }

    os.makedirs(REPORTS, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=float)
    print(f"\nwrote {args.out}")

    plot_convergence(os.path.join(REPORTS, "ea_convergence.png"),
                     (ea_out or {}).get("log", []), ctrl_out["log"],
                     (ea_out or {}).get("history", []), ctrl_out["history"])

    same_budget = (ea_out["calls"] if ea_out else 0) == ctrl_out["calls"]
    print("\n=== EA vs random search ===")
    print(f"budget: EA {ea_out['calls'] if ea_out else 0} fits | control {ctrl_out['calls']} fits"
          f" ({'matched' if same_budget else 'unmatched'})")
    if ea_out:
        print(f"EA champion fitness     : {ea_out['champion']['fitness']:.4f} "
              f"(score {ea_out['champion']['score_mean']:.4f})")
    print(f"random best fitness     : {ctrl_out['best']['fitness']:.4f} "
          f"(score {ctrl_out['best']['score_mean']:.4f})")
    print(f"total wall time         : {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
