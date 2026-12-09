"""Replay harness: run a Model Package row by row, exactly like the official grader.

The grader gives the model one *self-contained* evaluation block at a time: no
rows from before the block, at most 288 rows of window, ``update`` called once per
row in time order, the first 288 rows of the block are warm-up (predictions are
still required but not scored), scoring starts after that.

Usage
-----
    python ea_sdk/replay.py --package examples/constant --data data/train_benchmark_1.csv
    python ea_sdk/replay.py --package package_template --data data/train_benchmark_1.csv --splits walkforward
    python ea_sdk/replay.py --package package_template --data data/train_benchmark_1.csv --out reports/replay.json

The tool is not a sandbox: it imports and executes the package code directly.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import metrics, splits  # noqa: E402

WINDOW = 288
WARMUP = 288
LABEL_COL = "label"
TIME_COL = "time"


def load_manifest(package_dir: str) -> dict:
    with open(os.path.join(package_dir, "manifest.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_model_class(package_dir: str, entrypoint: str):
    module_name, _, attr = entrypoint.partition(":")
    module_path = os.path.join(package_dir, module_name + ".py")
    spec = importlib.util.spec_from_file_location(f"pkg_{abs(hash(package_dir))}_{module_name}", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, attr)


def validate_package_dir(package_dir: str) -> dict:
    """Check the four required root entries of a submission package."""
    problems = []
    for fname in ("manifest.json", "model.py", "requirements.txt"):
        if not os.path.isfile(os.path.join(package_dir, fname)):
            problems.append(f"missing {fname} at package root")
    manifest = {}
    if os.path.isfile(os.path.join(package_dir, "manifest.json")):
        try:
            manifest = load_manifest(package_dir)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"manifest.json is not valid JSON: {exc}")
        else:
            for key in ("schema_version", "benchmark_id", "entrypoint", "artifacts_dir", "requirements_file", "labels"):
                if key not in manifest:
                    problems.append(f"manifest.json missing key {key}")
            if manifest.get("labels") not in ([-1, 0, 1], (-1, 0, 1)):
                problems.append("manifest labels must be [-1, 0, 1]")
            art = manifest.get("artifacts_dir", "artifacts")
            if not os.path.isdir(os.path.join(package_dir, art)):
                problems.append(f"artifacts dir {art!r} not found")
    return {"ok": not problems, "problems": problems, "manifest": manifest}


def run_self_contained_section(model, data: pd.DataFrame, start: int, end: int, seed: int = 0,
                              window: int = WINDOW, warmup: int = WARMUP, label_col: str = LABEL_COL) -> dict:
    """Replay rows ``[start, end)`` of ``data`` as an independent evaluation set."""
    block = data.iloc[start:end].reset_index(drop=True)
    feat_cols = [c for c in block.columns if c != label_col]
    labels = block[label_col].to_numpy() if label_col in block.columns else None

    model.reset(seed)
    preds = np.empty(len(block), dtype=np.int64)
    delays = np.empty(len(block), dtype=np.float64)
    t_start = time.perf_counter()
    for i in range(len(block)):
        lo = max(0, i + 1 - window)
        win = block.iloc[lo:i + 1][feat_cols]
        now = win.iloc[-1][TIME_COL] if TIME_COL in feat_cols else i
        t0 = time.perf_counter()
        out = model.update(win, now)
        delays[i] = time.perf_counter() - t0
        # strict output validation, as the grader does
        if isinstance(out, bool) or not isinstance(out, (int, np.integer)):
            raise TypeError(f"row {start + i}: update() returned {type(out).__name__} ({out!r}), expected int")
        if int(out) not in (-1, 0, 1):
            raise ValueError(f"row {start + i}: update() returned {out!r}, not in {{-1, 0, 1}}")
        preds[i] = int(out)
    total = time.perf_counter() - t_start

    info = {
        "start": int(start),
        "end": int(end),
        "n_rows": int(len(block)),
        "wall_seconds": round(total, 3),
        "update_ms_mean": round(float(delays.mean() * 1000), 3),
        "update_ms_p99": round(float(np.percentile(delays, 99) * 1000), 3),
    }
    if labels is not None and np.any(pd.notna(labels)):
        # unlabelled rows (the file's tail) are excluded from scoring, as the grader does
        keep = np.zeros(len(block), dtype=bool)
        keep[warmup:] = True
        keep &= pd.notna(labels)
        info["metrics"] = metrics.evaluate(labels[keep].astype(int), preds[keep])
        info["_preds"] = preds
        info["_labels"] = labels
    return info


def replay_package(package_dir: str, data: pd.DataFrame, val_frac: float = 0.2, purge: int = 600,
                   scheme: str = "guide", count: int = 4, expanding: bool = True,
                   seed: int = 0, verbose: bool = True) -> dict:
    """Run the guide's single 80/20 block, or a walk-forward / purged-kfold sweep."""
    check = validate_package_dir(package_dir)
    if not check["ok"]:
        raise SystemExit("invalid package:\n  " + "\n  ".join(check["problems"]))
    manifest = check["manifest"]
    Model = load_model_class(package_dir, manifest.get("entrypoint", "model:Model"))
    model = Model(os.path.join(package_dir, manifest.get("artifacts_dir", "artifacts")))

    n = len(data)
    if scheme == "guide":
        pairs = [splits.guide_baseline_split(n, val_frac=val_frac, purge=purge)]
    elif scheme == "walkforward":
        pairs = splits.walk_forward(n, count=count, val_frac_total=val_frac, purge=purge, expanding=expanding)
    elif scheme == "purged":
        pairs = splits.purged_kfold(n, count=count, purge=purge, embargo=100)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")

    results = []
    for k, (_, ev) in enumerate(pairs):
        if verbose:
            print(f"[replay] section {k}: rows {ev[0]}..{ev[-1]} ({ev.size} rows)", flush=True)
        try:
            info = run_self_contained_section(model, data, int(ev[0]), int(ev[-1]) + 1, seed=seed)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            raise SystemExit(f"replay failed on section {k}")
        results.append(info)
        if verbose and "metrics" in info:
            m = info["metrics"]
            print(
                f"          AUC={m['auc']:.4f} F1={m['macro_f1']:.4f} "
                f"score={m['score_mean']:.4f} MCC={m['mcc']:.4f} BA={m['balanced_accuracy']:.4f} "
                f"({info['wall_seconds']:.1f}s, {info['update_ms_mean']:.2f} ms/row)",
                flush=True,
            )

    scored = [r["metrics"] for r in results if "metrics" in r]
    summary = {}
    if scored:
        for key in ("auc", "macro_f1", "score_mean", "score_product", "score_hmean", "mcc", "balanced_accuracy"):
            vals = [m[key] for m in scored]
            summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
    return {"package": package_dir, "scheme": scheme, "sections": results, "summary": summary}


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--splits", choices=["guide", "walkforward", "purged"], default="guide")
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--rolling", action="store_true", help="rolling instead of expanding walk-forward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the full JSON report here")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    data = pd.read_csv(args.data)
    if LABEL_COL not in data.columns:
        raise SystemExit(f"{args.data} has no {LABEL_COL!r} column")

    res = replay_package(
        args.package, data, val_frac=args.val_frac, purge=args.purge, scheme=args.splits,
        count=args.count, expanding=not args.rolling, seed=args.seed, verbose=not args.quiet,
    )

    if not args.quiet:
        print("\n=== summary ===")
        for k, v in res["summary"].items():
            print(f"{k:>18}: {v['mean']:.4f} +- {v['std']:.4f}   {['%.4f' % x for x in v['values']]}")
        for r in res["sections"]:
            if "metrics" in r:
                m = r["metrics"]
                print(f"\nsection {r['start']}..{r['end']}  confusion (rows=truth, cols=pred -1/0/1):")
                for row in m["confusion_matrix"]:
                    print("   ", row)
                for c in (-1, 0, 1):
                    pc = m["per_class"][c]
                    print(f"    class {c:>2}: P={pc['precision']:.3f} R={pc['recall']:.3f} "
                          f"F1={pc['f1']:.3f} support={pc['support']} predicted={pc['predicted']}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        clean = json.loads(json.dumps(res, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o))
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(clean, fh, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
