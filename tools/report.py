"""Assemble every recorded experiment into a single markdown report.

    python tools/report.py --out reports/final_report.md

Reads ``reports/experiments.jsonl`` (benchmarks), ``reports/ea_run.json`` (search),
``reports/final_model.json`` (shipped model + hold-out replay) and writes one document
with the tables from the project requirements: baselines, model zoo, feature ablation,
imbalance handling, EA vs random search, final hold-out metrics, confusion matrix, per
class precision/recall/F1, prediction distribution and runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.data import REPO  # noqa: E402

REPORTS = os.path.join(REPO, "reports")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def md_table(rows, header):
    if not rows:
        return "_no data_"
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def f(x, n=4):
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def section_baselines(recs):
    rows = [[r["name"], f(r.get("auc")), f(r.get("macro_f1")), f(r.get("score_mean")),
             f(r.get("score_product")), f(r.get("mcc"))] for r in recs]
    return md_table(rows, ["model", "AUC", "Macro-F1", "score (mean)", "score (product)", "MCC"])


def section_zoo(recs):
    rows = [[r["name"], f(r.get("auc")), f(r.get("macro_f1")), f(r.get("score_mean")),
             f(r.get("score_product")), f(r.get("mcc")), f(r.get("score_mean_std"), 3),
             f"{r.get('seconds', float('nan')):.0f}s"] for r in recs]
    return md_table(rows, ["model", "AUC", "Macro-F1", "score", "AUC*F1", "MCC", "score std", "fit time"])


def section_ablation(recs):
    rows = [[r["name"].replace("ablation_", ""), r.get("n_features", ""), f(r.get("auc")),
             f(r.get("macro_f1")), f(r.get("score_mean"))] for r in recs]
    return md_table(rows, ["feature set", "#features", "AUC", "Macro-F1", "score"])


def section_imbalance(recs):
    rows = [[r["name"].replace("imbalance_", "").replace("_", " "), f(r.get("auc")),
             f(r.get("macro_f1")), f(r.get("score_mean")), f(r.get("mcc"))] for r in recs]
    return md_table(rows, ["variant", "AUC", "Macro-F1", "score", "MCC"])


def section_ea(ea):
    if not ea or not ea.get("ea"):
        return "_search results not found — run `python training/optimize.py`_"
    lines = []
    champ = ea["ea"]["champion"]
    lines.append(f"**Champion** — model `{champ['params']['model']}`, "
                 f"{champ['n_features']} features, walk-forward score {f(champ['score_mean'])}, "
                 f"fitness {f(champ['fitness'])} (parsimony penalty {f(champ.get('penalty'))}), "
                 f"score std across folds {f(champ.get('score_mean_std'), 3)}.")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(champ["params"], indent=2))
    lines.append("```")
    lines.append("")
    log = ea["ea"]["log"]
    rows = [[l["generation"], f(l["best_fitness"]), f(l["best_score"]), f(l["mean_fitness"]),
             l["front_size"], l["evaluations"], f"{l['elapsed_s']:.0f}s"] for l in log]
    lines.append(md_table(rows, ["generation", "best fitness", "best score", "mean fitness",
                                 "Pareto front", "fits so far", "elapsed"]))
    pareto = sorted(ea["ea"]["pareto"], key=lambda r: -r["fitness"])[:8]
    lines.append("")
    lines.append("Top Pareto members (accuracy vs complexity):")
    lines.append("")
    rows = [[r["params"]["model"], r["n_features"], f(r["score_mean"]), f(r["fitness"])]
            for r in pareto]
    lines.append(md_table(rows, ["model", "#features", "score", "fitness"]))
    lines.append("")
    ea_calls = ea["ea"]["calls"]
    ctrl = ea.get("control", {})
    ctrl_best = ctrl.get("best", {})
    rows = [["NSGA-II", ea_calls, f(champ["score_mean"]), f(champ["fitness"]), champ["n_features"]],
            ["random search (same budget)", ctrl.get("calls", ""), f(ctrl_best.get("score_mean")),
             f(ctrl_best.get("fitness")), ctrl_best.get("n_features", "")]]
    lines.append(md_table(rows, ["searcher", "fits", "best score", "best fitness", "#features"]))
    lines.append("")
    if ea_calls and ctrl.get("calls"):
        d = champ["fitness"] - ctrl_best.get("fitness", 0.0)
        verdict = ("the evolutionary search wins" if d > 0.002 else
                   "the two are within noise — random search would suffice"
                   if abs(d) <= 0.002 else "random search wins")
        lines.append(f"Delta fitness (EA − random) = **{d:+.4f}** → {verdict}. "
                     f"Matched budget of {ea_calls} fits each.")
    return "\n".join(lines)


def section_selection(sel):
    if not sel:
        return "_no re-evaluation found — run `python training/select.py`_"
    rows = [[r["name"], r["params"]["model"], r["n_features"], f(r["score_mean"]),
             f(r["score_mean_std"], 3), f(r["auc"]), f(r["macro_f1"]), f(r["fitness"])]
            for r in sorted(sel["candidates"], key=lambda r: -r["score_mean"])]
    txt = md_table(rows, ["candidate", "model", "#features", "score", "score std",
                          "AUC", "Macro-F1", "fitness"])
    txt += ("\n\nThe GA scores genomes on a cheap proxy (subsampled rows, half-size ensembles). "
            "Survivors are re-scored here with full ensembles and all training rows on the same "
            "folds, so the final pick is not made on the proxy. Winner: "
            f"**{sel['winner']['name']}** (score {f(sel['winner']['score_mean'])}, "
            f"{sel['winner']['n_features']} features).")
    return txt


def section_final(final):
    if not final:
        return "_no shipped model yet — run `python training/finalize.py`_"
    lines = [f"* built {final['created']} from **{final['source']}**",
             f"* model: `{final['params']['model']}` with {final['n_features']} features, "
             f"package size {final['package_mb']:.2f} MB",
             f"* class offsets (log-prior shift −1/0/+1): {np.round(final['offsets'], 3).tolist()}"]
    rep = final.get("replay")
    if rep:
        s = rep["summary"]
        lines += ["", f"Hold-out replay (`{rep['scheme']}` split, purged, 288-row warm-up):", ""]
        rows = [[k, f(v["mean"]), f(v["std"]), f"{v['mean']:.4f} ± {v['std']:.4f}"]
                for k, v in s.items()]
        lines.append(md_table(rows, ["metric", "mean", "std", "mean ± std"]))
        for sec in rep["sections"]:
            m = sec.get("metrics")
            if not m:
                continue
            lines += ["", f"Block {sec['start']}..{sec['end']} ({sec['update_ms_mean']} ms/row, "
                          f"{sec['wall_seconds']:.0f}s total):", "",
                      "Confusion matrix (rows = truth, cols = predicted −1/0/1):", ""]
            lines.append("```")
            for row in m["confusion_matrix"]:
                lines.append("  " + str(row))
            lines.append("```")
            lines += [""]
            rows = [[c, f(pp["precision"]), f(pp["recall"]), f(pp["f1"]), pp["support"], pp["predicted"]]
                    for c, pp in m["per_class"].items()]
            lines.append(md_table(rows, ["class", "precision", "recall", "F1", "support", "predicted"]))
            lines += ["", f"Prediction distribution: {m['pred_distribution']}  |  "
                          f"truth: {m['true_distribution']}  |  accuracy {f(m['accuracy'])}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPORTS, "final_report.md"))
    args = ap.parse_args(argv)

    recs = read_jsonl(os.path.join(REPORTS, "experiments.jsonl"))
    by_kind = {}
    for r in recs:
        by_kind.setdefault(r.get("kind"), []).append(r)
    # keep the most recent record per (kind, name)
    for k, v in by_kind.items():
        seen = {}
        for r in v:
            seen[r["name"]] = r
        by_kind[k] = list(seen.values())

    ea = final = selection = None
    for path, key in ((os.path.join(REPORTS, "ea_run.json"), "ea"),
                      (os.path.join(REPORTS, "final_model.json"), "final"),
                      (os.path.join(REPORTS, "selection.json"), "selection")):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                if key == "ea":
                    ea = json.load(fh)
                elif key == "selection":
                    selection = json.load(fh)
                else:
                    final = json.load(fh)

    doc = f"""# Phase 1 report — three-class (-1/0/1) classification

_Generated {time.strftime('%Y-%m-%d %H:%M')} by `tools/report.py` from the JSON logs in
`reports/`. Every number is reproducible with the commands in `docs/SETUP.md`._

## 1. Baselines

{section_baselines(by_kind.get('baseline', []))}

Constant predictors are the floor: AUC is exactly 0.5 and Macro-F1 is low because two
classes are never predicted. `docs/METHODS.md` §1 explains why.

## 2. Model zoo (identical purged walk-forward folds)

{section_zoo(by_kind.get('zoo', []))}

## 3. Feature-family ablation

{section_ablation(by_kind.get('ablation', []))}

## 4. Class imbalance handling

{section_imbalance(by_kind.get('imbalance', []))}

## 5. Evolutionary search vs random search

{section_ea(ea)}

## 6. Full-strength re-evaluation of the search survivors

{section_selection(selection)}

## 7. Shipped package and hold-out evaluation

{section_final(final)}

## 8. Conclusions

* Validation is purged and back-to-front only; the final hold-out tail is touched once.
* Features are causal by construction (train and inference share one implementation) and
  every preprocessing statistic is fitted on training rows and stored in `artifacts/`.
* The score is driven by the hard-label operating point, so decision offsets are tuned on
  validation data under the same metric the leaderboard uses.
* The package is deterministic given `reset(seed)`, CPU only, dependency-free beyond the
  pre-installed stack, and small (see the size above).
"""
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
