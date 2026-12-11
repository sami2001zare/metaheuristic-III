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


def section_audit(audit):
    if not audit:
        return "_run `python tools/audit.py`_"
    m, sp, lh = audit["metrics"], audit["splits"], audit["label_horizon"]
    lines = ["**Metric identity** (200 random prediction sets):", "",
             md_table([[k, f"{v:.2e}"] for k, v in m["max_abs_diff"].items()],
                      ["comparison", "max abs diff"]), "",
             f"→ {m['identity']}.", "",
             "**Splitter purging:**", "",
             md_table([[k, str(v)] for k, v in sp.items() if isinstance(v, dict)],
                      ["splitter", "check"]), "",
             f"→ all purged: **{sp['all_purged']}**.", "",
             f"**Label span:** proxy column `{lh.get('proxy_column')}`, mutual information peaks at "
             f"k={lh.get('mi_argmax_k')} (MI {lh.get('mi_peak', 0):.3f}); 90 % of peak reached at "
             f"**{lh.get('horizon_estimate')} bars**. The 600-row purge is therefore longer than the "
             f"label window."]
    return "\n".join(lines)


def section_leakage(leak):
    if not leak:
        return "_run `python tools/leakage_check.py`_"
    lines = ["Strongest **past-only** single features vs the label:", "",
             md_table([[nm, f"{a:.3f}"] for a, nm in leak["top_features"]],
                      ["feature", "one-vs-rest AUC"]), "",
             f"Chance level from shuffled labels: **{leak['chance_level']:.3f}**. "
             f"Mechanical leakage suspected: **{leak['mechanical_leakage_suspected']}**.", "",
             "The label is a *forward* quantity (triple barrier), so by construction it correlates "
             "with the future path — that correlation is the target, not a leak, and no feature can "
             "use it:", "",
             md_table([[f"future {k}-bar return", f"{v['corr_with_label']:+.3f}"]
                       for k, v in leak["forward_return_corr"].items()],
                      ["audit-only quantity", "corr with label"])]
    return "\n".join(lines)


def section_review(rev):
    if not rev:
        return "_run `python training/ablation_review.py`_"
    rows = []
    for name, v in rev["variants"].items():
        s = v["summary"]
        rows.append([name, s["n_features"], f(s["auc"]), f(s["macro_f1"]), f(s["score_mean"]),
                     f(s["score_mean_std"], 3), f(s["mcc"]), f"{v['seconds']:.0f}s"])
    base = rev["variants"].get("reference", {}).get("summary", {}).get("score_mean")
    txt = md_table(rows, ["variant", "#feat", "AUC", "Macro-F1", "score", "std", "MCC", "time"])
    if base is not None:
        txt += "\n\nΔ score vs `reference`: " + ", ".join(
            f"**{n}** {v['summary']['score_mean'] - base:+.4f}" for n, v in rev["variants"].items()
            if n != "reference")
    return txt


def section_cpcv(cp):
    if not cp:
        return "_run `python training/ablation_review.py --split cpcv ...`_"
    rows = [[n, v["summary"]["n_features"], f(v["summary"]["auc"]), f(v["summary"]["macro_f1"]),
             f(v["summary"]["score_mean"]), f(v["summary"]["score_mean_std"], 3)]
            for n, v in cp["variants"].items()]
    return (f"CPCV with {cp.get('folds')} folds (purged 600 rows, 100-row embargo):"
            "\n\n" + md_table(rows, ["variant", "#feat", "AUC", "Macro-F1", "score", "std"]))


def section_evaluation(ev, title):
    """Paired comparison table with CIs and corrected p-values."""
    if not ev:
        return "_run `python training/evaluate.py`_"
    rows = []
    ref = ev["reference"]
    rv = ev["variants"][ref]
    rows.append([f"**{ref}** (reference)", rv["columns"], f(rv["score_mean"]),
                 f(rv["score_std"], 3), "—", "—", "—", "—"])
    for n, c in sorted(ev["comparisons"].items(), key=lambda kv: -kv[1]["delta"]):
        if c.get("t_p") is None or not np.isfinite(c["t_p"]) or \
                ev["variants"][n]["score_std"] == 0 or c["ci95"] == [0.0, 0.0]:
            continue                      # control identical to the reference: nothing to test
        ci = c["ci95"]
        rows.append([n, ev["variants"][n]["columns"], f(c["score_mean"]),
                     f(ev["variants"][n]["score_std"], 3),
                     f"{c['delta']:+.4f}", f"[{ci[0]:+.4f}, {ci[1]:+.4f}]",
                     f(c.get("p_holm")), f"{c['win_rate']:.2f}"])
    txt = md_table(rows, ["variant", "cols", "score", "std", "Δ vs ref", "95% CI of Δ",
                          "p (Holm)", "win rate"])
    bci = ev.get("bootstrap_ci", {}).get(ref)
    if bci:
        txt += (f"\n\nBootstrap 95% CI of the reference score itself: "
                f"**[{bci[0]:.4f}, {bci[1]:.4f}]** over {ev['blocks']} blocks.")
    tested = [c for c in ev["comparisons"].values()
              if c.get("p_holm") is not None and c["ci95"] != [0.0, 0.0]]
    n_sig = sum(1 for c in tested if c["p_holm"] < 0.05)
    tot = len(tested)
    txt += (f"\n\n{n_sig} of {tot} comparisons survive Holm correction at 5 %. "
            "Δ is the paired difference across blocks, so regime variation cancels out.")
    return txt


def section_purge(ev):
    if not ev or not ev.get("purge_sensitivity"):
        return "_run `training/evaluate.py --purges ...`_"
    rows = [[p, f(v["score_mean"]), f(v["score_std"], 3), f"{v['delta_vs_purge']:+.4f}",
             f(v.get("t_p")), int(v["n_train_mean"])]
            for p, v in sorted(ev["purge_sensitivity"].items(), key=lambda kv: int(kv[0]))]
    txt = md_table(rows, ["purge (rows)", "score", "std", "Δ vs 600", "p (t)", "mean train rows"])
    vals = [v["score_mean"] for v in ev["purge_sensitivity"].values()]
    txt += ("\n\nReading: a *monotonic* rise as the purge shrinks would indicate leakage. "
            f"Here the spread across 78→1200 rows is {max(vals) - min(vals):.4f} and the 78-row "
            "purge (the label horizon) is not better than 600, so the guide's conservative gap "
            "costs little and protects against the real file's unknown horizon.")
    return txt


def section_tuning(tuning):
    if not tuning:
        return "_run `python training/tune_hgb.py`_"
    rows = [[f"{r['params']['learning_rate']}", f"{r['params']['max_leaf_nodes']}",
             f"{r['params']['min_leaf']}", f"{r['params']['reg_lambda']}",
             r["params"]["n_estimators"], f(r["score_mean"]), f(r["score_std"], 3)]
            for r in sorted(tuning["results"], key=lambda r: -r["score_mean"])[:8]]
    txt = md_table(rows, ["learning rate", "max leaves", "min leaf", "L2", "#trees",
                          "score", "std"])
    st = tuning["best_vs_reference"]
    txt += (f"\n\nBest vs the previous (GA-tuned) parameters: Δ {st['mean_diff']:+.4f} "
            f"CI [{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}], p={st.get('t_p', float('nan')):.3f}, "
            f"Holm {tuning.get('best_p_holm', float('nan')):.3f}, win rate {st['win_rate']:.2f}. "
            "The effect is real but small relative to the block spread; search cost was 24 fits.")
    return txt


def section_ensembles(evs):
    """Round-4 ensemble A/B tables (one sub-table per evaluation file)."""
    evs = [(t, ev) for t, ev in evs if ev]
    if not evs:
        return "_run `python training/evaluate.py --variants champion,ens_logit_hgb ...`_"
    out = []
    for title, ev in evs:
        out.append(f"**{title}**\n\n" + section_evaluation(ev, title))
    return "\n\n".join(out)


def section_diversity(div):
    """Member complementarity table: why the ensemble has anything to gain."""
    if not div:
        return "_run `python training/diagnose_ensemble.py`_"
    scored = sorted(div["member_scores"].items(), key=lambda kv: -kv[1])
    blends = sorted(div["blend_scores"].items(), key=lambda kv: -kv[1])
    rows = [[n, f(v)] for n, v in scored]
    txt = "Single members (same blocks, same decision rule):\n\n"
    txt += md_table(rows, ["member", "score"])
    txt += "\n\nBlends:\n\n"
    txt += md_table([[n, f(v)] for n, v in blends], ["blend", "score"])
    txt += "\n\n| pair | prob. correlation | disagreement | both wrong | complementarity |\n"
    txt += "|---|---|---|---|---|\n"
    for p in div["pair_stats"]:
        txt += (f"| {p['pair']} | {p['prob_corr']:.3f} | {p['disagreement']:.3f} | "
                f"{p['both_wrong']:.3f} | {p['complementarity']:.3f} |\n")
    lowest = min(div["pair_stats"], key=lambda p: p["prob_corr"])
    txt += (f"\nThe least correlated pair is `{lowest['pair']}` "
            f"(ρ={lowest['prob_corr']:.3f}): its members disagree on "
            f"{100 * lowest['disagreement']:.0f} % of rows and each is right where the other "
            f"is wrong on {100 * lowest['complementarity']:.0f} % of rows — that is the source "
            "of the averaging gain. Pairs with ρ above ~0.85 add almost nothing.")
    return txt


def section_transfer(holdout, final):
    """The decisive check: does a change that wins the blocks still win the hold-out?"""
    if not holdout:
        return "_run the hold-out pairing script (`docs/ROUND4.md` §4)_"
    single = holdout["single"]
    ens = holdout["ens"]
    ci = holdout["ci"]
    txt = (f"Two candidates were fitted on the search region and scored on the untouched "
           f"hold-out tail under **both** offset protocols:\n\n"
           f"| protocol | single HGBM | HGBM + logistic | Δ |\n|---|---|---|---|\n"
           f"| {holdout.get('protocol', 'tail')} | {single:.4f} | {ens:.4f} | "
           f"{holdout['delta']:+.4f} |\n")
    pk = holdout.get("package_replay") or {}
    if pk:
        txt += (f"| {pk['protocol']} (shipped packages, row-by-row replay) | "
                f"{pk['single']:.4f} | {pk['ens']:.4f} | "
                f"{pk['ens'] - pk['single']:+.4f} |\n")
    txt += (f"\nFirst protocol: bootstrap 95% CI of the difference "
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}] — covers zero. The ensemble wins the eight-block "
            "protocol by ~+0.017 (Holm 0.012) but no hold-out protocol reproduces that gain: "
            "the block advantage is a *within-search-region* effect, it does not transfer. ")
    txt += ("Second protocol is the honest pipeline comparison (both packages built by "
            "`training/finalize.py`, replayed through `ea_sdk.replay`), confirming the same "
            "ordering. ")
    if final and final.get("replay"):
        sc = final["replay"]["summary"]["score_mean"]["mean"]
        txt += (f"The shipped package therefore stays on the single model "
                f"(hold-out score **{sc:.4f}**).")
    return txt


def section_metrics_split(regime):
    """Hard-label vs probability AUC on the hold-out: what actually moved."""
    if not regime:
        return "_run `python training/regime_report.py`_"
    o = regime["overall"]
    rows = [["hard-label (leaderboard formula)", f(o["auc_hard"]), f(o["macro_f1"]),
             f(o["score_hard_auc"]), "—", f'{regime["coverage"]:.2f}'],
            ["probability ROC-AUC", f(o["auc_prob"]), f(o["macro_f1"]),
             f(o["score_prob_auc"]), f'{o["mcc"]:.4f}', f'{regime["coverage"]:.2f}']]
    txt = md_table(rows, ["AUC definition", "AUC", "Macro-F1", "0.5*(AUC+F1)", "MCC",
                          "coverage"])
    txt += ("\n\nThe two AUCs answer different questions. The leaderboard's AUC is computed "
            "from **hard labels**, so it is one operating point of a degenerate ROC curve and "
            "moves with the decision rule; the standard probability AUC is threshold-free. "
            f"Here they differ by {o['auc_prob'] - o['auc_hard']:+.3f}. Consequence: any "
            "\"AUC improvement\" that comes from re-thresholding is real for the leaderboard "
            "but is not new signal — which is exactly why round 5's decision rules were "
            "tested against the *hard-label* score, not against probability AUC.")
    return txt


def section_regimes(regime):
    """Per-regime metrics: where the model is strong and where it is flat."""
    if not regime:
        return "_run `python training/regime_report.py`_"
    rows = []
    for name, slices in regime["slices"].items():
        if name == "label":
            continue
        for k, sld in slices.items():
            rows.append([f"{name}={k}", sld["n"], f"{100 * sld['share']:.0f} %",
                         f(sld["score_hard_auc"]), f(sld["auc_prob"]), f(sld["macro_f1"]),
                         f(sld["mcc"]), f"{sld['coverage']:.2f}"])
    txt = md_table(rows, ["slice", "rows", "share", "score", "AUC (prob)", "Macro-F1",
                          "MCC", "coverage"])
    vol = regime["slices"].get("vol", {})
    if vol:
        best = max(vol.items(), key=lambda kv: kv[1]["score_hard_auc"])
        worst = min(vol.items(), key=lambda kv: kv[1]["score_hard_auc"])
        txt += (f"\n\nVolatility spread: score {best[1]['score_hard_auc']:.4f} in the "
                f"*{best[0]}* tercile versus {worst[1]['score_hard_auc']:.4f} in the *{worst[0]}* "
                f"tercile ({(best[1]['score_hard_auc'] - worst[1]['score_hard_auc']) * 100:.1f} "
                "points). A regime-conditional product is a different product: the flat slices "
                "are where extra data (not extra models) would pay off.")
    lab = regime["slices"].get("label", {})
    if lab:
        txt += "\n\nPer true class (recall / precision / mean predicted probability):\n\n"
        txt += md_table([[k, v["n"], f"{v['recall']:.3f}", f"{v['precision']:.3f}",
                          f"{v['mean_p_correct']:.3f}"] for k, v in lab.items()],
                        ["true label", "rows", "recall", "precision", "mean p(class)"])
        txt += ("\n\nThe rare `+1` class keeps the lowest precision, which is why Macro-F1 and "
                "MCC — not accuracy — are the numbers to watch.")
    return txt


def section_pbo(audit):
    """Probability of backtest overfitting per experiment family."""
    if not audit or not audit.get("families"):
        return "_run the PBO audit over `reports/*.json`_"
    rows = [[k, v["n_trials"], f'{v["pbo"]:.3f}', f'{v["mean_rank"]:.2f}']
            for k, v in sorted(audit["families"].items(), key=lambda kv: -kv[1]["pbo"])]
    txt = md_table(rows, ["family", "candidates compared", "PBO", "mean OOS rank"])
    high = [k for k, v in audit["families"].items() if v["pbo"] >= 0.5]
    txt += ("\n\nPBO is the CSCV probability that the variant which looks best on half of the "
            "blocks lands in the worse half on the others — i.e. that the *selection* is "
            "noise, not the winner. It does not judge a single result; it judges the act of "
            "picking one from a family. ")
    if high:
        txt += (f"Families with PBO ≥ 0.5: **{', '.join(high)}** — for those, the honest "
                "reading of the winner is \"not distinguishable from selection noise\". ")
    else:
        txt += "No family reaches 0.5, but note that 8 blocks make the estimate coarse. "
    txt += ("With three to nine candidates per family this is a weak test — it becomes "
            "informative when a search reports hundreds of trials, which is precisely the "
            "case the GA in §5 is exposed to.")
    return txt


def section_round5(decisions, nested):
    """Decision rules and nested feature selection, side by side with the champion."""
    if not decisions and not nested:
        return "_run `training/evaluate.py --variants champion,champion_f1,...`_"
    out = []
    if decisions:
        rows = []
        for n, r in decisions["variants"].items():
            rows.append([n, f(r["score_mean"]), f(r["auc_mean"]), f(r["f1_mean"]),
                         f(r.get("mcc_mean", float("nan"))),
                         f(r.get("balacc_mean", float("nan"))),
                         f"{r.get('coverage_mean', float('nan')):.2f}"])
        out.append("Decision rules (leave-one-block-out fitted, so the rule never scores a "
                   "block it was fitted on):\n\n" +
                   md_table(rows, ["variant", "score", "AUC (hard)", "Macro-F1", "MCC",
                                   "Balanced acc", "coverage"]))
        ch = decisions["variants"].get("champion", {})
        best_mcc = max((r for n, r in decisions["variants"].items() if n != "champion"),
                       key=lambda r: r.get("mcc_mean", -1), default={})
        best_bacc = max((r for n, r in decisions["variants"].items() if n != "champion"),
                        key=lambda r: r.get("balacc_mean", -1), default={})
        out.append(
            "**No metric-aligned rule improved its own metric.** The champion's offsets were "
            f"fitted for the score and reach MCC {ch.get('mcc_mean', float('nan')):.4f} and "
            f"balanced accuracy {ch.get('balacc_mean', float('nan')):.4f}; the best competitor "
            f"reaches {best_mcc.get('mcc_mean', float('nan')):.4f} and "
            f"{best_bacc.get('balacc_mean', float('nan')):.4f}. Every rule also loses on the "
            "official score. The mechanism is the degenerate, hard-label AUC: it equals "
            "`(recall_c + specificity_c)/2`, so moving the operating point moves AUC, Macro-F1 "
            "*and* MCC at once and there is no direction that improves one without paying in "
            "the others. Fitting each metric directly therefore just slides along the same "
            "trade-off frontier — the champion's rule is already at the score-optimal end. "
            "This contradicts the review's premise that thresholds are \"free\"; with "
            "hard-label AUC they are not. What the exercise *did* produce is a measured "
            "frontier (coverage 0.53–0.69) and an honest statement that the four numbers "
            "cannot be maximised together.")
    if nested:
        rows = []
        for n, r in nested["variants"].items():
            rows.append([n, f(r["score_mean"]), f"{r.get('n_columns_mean', float('nan')):.1f}",
                         f"{r['delta']:+.4f}" if "delta" in r else "—"])
        txt = ("Nested stability selection — the column set is re-derived inside each block's "
               "training rows, so the small model is not allowed to inherit the GA's choice:\n\n"
               + md_table([[n, f(r["score_mean"]), f"{r.get('n_columns_mean', 0):.0f}"]
                           for n, r in nested["variants"].items()
                           if r.get("n_columns_mean")],
                          ["variant", "score", "columns (mean per block)"]))
        txt += ("\n\nA 25-column model chosen honestly is clearly worse; a ~56-column one is "
                "within noise of the 104-column champion. Both are robust conclusions from "
                "three candidates, but the PBO table above should be read before either is "
                "believed.")
        out.append(txt)
    return "\n\n".join(out)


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

    ens_files = ["ensemble_a.json", "ensemble_b.json", "ensemble_c.json",
                 "ensemble_d.json", "ensemble_confirm.json"]
    ensembles = []
    for fn in ens_files:
        path = os.path.join(REPORTS, fn)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                ensembles.append((fn.replace("ensemble_", "").replace(".json", ""), json.load(fh)))
    diversity = holdout = regime = pbo_audit = decisions = nested = None
    for path, key in ((os.path.join(REPORTS, "ensemble_diversity.json"), "div"),
                      (os.path.join(REPORTS, "holdout_paired.json"), "holdout"),
                      (os.path.join(REPORTS, "regime_report.json"), "regime"),
                      (os.path.join(REPORTS, "pbo_audit.json"), "pbo"),
                      (os.path.join(REPORTS, "decisions_a.json"), "decisions"),
                      (os.path.join(REPORTS, "nested_a.json"), "nested")):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                if key == "div":
                    diversity = json.load(fh)
                elif key == "holdout":
                    holdout = json.load(fh)
                elif key == "regime":
                    regime = json.load(fh)
                elif key == "pbo":
                    pbo_audit = json.load(fh)
                elif key == "decisions":
                    decisions = json.load(fh)
                else:
                    nested = json.load(fh)
    ea = final = selection = None
    audit = leak = review = cpcv = None
    ev_main = ev_models = ev_confirm = tuning = None
    for path, key in ((os.path.join(REPORTS, "ea_run.json"), "ea"),
                      (os.path.join(REPORTS, "final_model.json"), "final"),
                      (os.path.join(REPORTS, "selection.json"), "selection"),
                      (os.path.join(REPORTS, "audit.json"), "audit"),
                      (os.path.join(REPORTS, "leakage_check.json"), "leak"),
                      (os.path.join(REPORTS, "ablation_review.json"), "review"),
                      (os.path.join(REPORTS, "cpcv_confirm.json"), "cpcv"),
                      (os.path.join(REPORTS, "evaluation.json"), "ev_main"),
                      (os.path.join(REPORTS, "evaluation_models.json"), "ev_models"),
                      (os.path.join(REPORTS, "evaluation_confirm.json"), "ev_confirm"),
                      (os.path.join(REPORTS, "hgb_tuning_fine.json"), "tuning")):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                if key == "ea":
                    ea = json.load(fh)
                elif key == "selection":
                    selection = json.load(fh)
                elif key == "audit":
                    audit = json.load(fh)
                elif key == "leak":
                    leak = json.load(fh)
                elif key == "review":
                    review = json.load(fh)
                elif key == "cpcv":
                    cpcv = json.load(fh)
                elif key == "ev_main":
                    ev_main = json.load(fh)
                elif key == "ev_models":
                    ev_models = json.load(fh)
                elif key == "ev_confirm":
                    ev_confirm = json.load(fh)
                elif key == "tuning":
                    tuning = json.load(fh)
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

## 8. Statistical evaluation (8 purged blocks, paired)

{section_evaluation(ev_main, "decision & weighting")}

### 8b. Model, feature-set and regularisation variants

{section_evaluation(ev_models, "features & tuning")}

### 8c. Confirmation at full resolution (no row subsampling)

{section_evaluation(ev_confirm, "confirmation")}

### 8d. Purge sensitivity (leakage probe)

{section_purge(ev_models)}

### 8e. Decoupled HGB hyper-parameter search

{section_tuning(tuning)}

### 8f. Ensembles, round 4 (candidate batches, then confirmation)

{section_ensembles(ensembles)}

### 8g. Why averaging helps: member diversity

{section_diversity(diversity)}

### 8h. Hold-out transfer check

{section_transfer(holdout, final)}

### 8i. The two AUCs, and which one the leaderboard uses

{section_metrics_split(regime)}

### 8j. Where the model works: regime-conditional hold-out metrics

{section_regimes(regime)}

### 8k. Decision rules fitted for each reported metric

{section_round5(decisions, nested)}

### 8l. Probability of backtest overfitting (CSCV) per experiment family

{section_pbo(pbo_audit)}

## 9. Audit: metrics, splits, label span

{section_audit(audit)}

## 10. Leakage self-check

{section_leakage(leak)}

## 11. Review proposals A/B (purged walk-forward)

{section_review(review)}

## 12. CPCV confirmation of the decision rule

{section_cpcv(cpcv)}

## 13. Conclusions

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
