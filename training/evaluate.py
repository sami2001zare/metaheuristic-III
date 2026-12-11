"""Statistically powered comparison of model variants.

Design
------
1. **One block layout for everyone.**  The search region (first 80 % of the file) is cut
   into ``--blocks`` contiguous blocks separated from each other by a purge gap.  Every
   tested variant is evaluated on exactly the same blocks, so differences are paired.
2. **Out-of-sample predictions are cached once.**  For each (variant, block) we fit *once*
   and store the probabilities; all decision rules are then fitted on other blocks and
   applied to this block, so no decision rule ever sees the scores it is tuned on.
3. **Purge / embargo are measured, not assumed.**  Passing ``--purges 100,234,600`` reruns
   the reference variant with narrower gaps.  If scores jump when the gap shrinks, there is
   hidden leakage; if they do not move, the guide's 600-row gap is safe and 4x smaller would
   have kept more training data.
4. **Differences get statistics.**  Paired t-test and Wilcoxon signed-rank over the block
   scores, plus a paired bootstrap CI, for the reference variant against every other one.
   Holm correction over the family of comparisons.
5. **Bootstrap CI of the score itself** (block resampling) so the report quotes an interval,
   not a point.

    python training/evaluate.py --data data/train_benchmark_1.csv --blocks 8
    python training/evaluate.py --purges 100,234,600 --blocks 6 --variants champion
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import metrics                                  # noqa: E402
from training import core, variants                         # noqa: E402
from training.champion import load_champion                 # noqa: E402
from training.data import REPO, build_dataset                # noqa: E402
from training.experiments import SEARCH_FRAC                # noqa: E402
from training.weights import weights_for_positions          # noqa: E402

REPORTS = os.path.join(REPO, "reports")
HORIZON = 78          # label span from tools/audit.py
WARMUP = 288          # scored rows per block start after the official warm-up


# ---------------------------------------------------------------------------------
# block layout
# ---------------------------------------------------------------------------------
def block_layout(n: int, n_blocks: int, purge: int, stride: int = 1, embargo: int = 0) -> list:
    """Contiguous, mutually purged evaluation blocks inside the search region."""
    n_search = int(n * SEARCH_FRAC)
    # the first block always needs a training set in front of it, so the *evaluation* rows
    # are laid out over [first_train, n_search) with first_train >= a sane minimum
    first_train = max(purge + 2000, min(int(0.25 * n_search), n_search // 3))
    span = n_search - first_train
    size = span // n_blocks
    blocks = []
    for b in range(n_blocks):
        start = first_train + b * size
        end = first_train + (b + 1) * size if b < n_blocks - 1 else n_search
        if end - start <= WARMUP + 50:
            continue
        blocks.append({"index": b, "eval_start": start, "eval_end": end,
                       "train_end": start - purge - embargo})
    return blocks


def subset(pos, labelled, stride=1):
    pos = np.asarray(pos, dtype=int)
    pos = pos[labelled[pos]]
    return pos[::stride] if stride > 1 else pos


# ---------------------------------------------------------------------------------
# fitting one (variant, block) and caching the probabilities
# ---------------------------------------------------------------------------------
def _inner_oof(ds, X, tr_pos, members, champ_params, seed, n_inner=4, n_jobs=2):
    """OOF member probabilities for the *training rows* (leakage-safe meta-feature source).

    The training rows are split into ``n_inner`` consecutive folds; each fold is predicted
    by members fitted on the other folds.  Nothing from the evaluation block is involved.
    """
    from training.ensembles import fit_members

    order = np.argsort(tr_pos)
    tr_pos = np.asarray(tr_pos)[order]
    chunks = np.array_split(np.arange(len(tr_pos)), n_inner)
    oof = None
    for i, ch in enumerate(chunks):
        if len(ch) < 100:
            continue
        held = tr_pos[ch]
        other = np.concatenate([c for j, c in enumerate(chunks) if j != i])
        fit_pos = tr_pos[other]
        p = fit_members(X[fit_pos], ds.y[fit_pos], X[held], members, champ_params,
                        seed=seed + i, n_jobs=n_jobs)
        if oof is None:
            oof = np.full((p.shape[0], len(tr_pos), 3), np.nan)
        oof[:, ch, :] = p
    return (tr_pos, oof) if oof is not None else (tr_pos, None)


def fit_ensemble_on_block(ds, cols, block, spec, champ_params, seed, stride, n_jobs=2):
    """Fit every member on the block's training rows and combine them safely."""
    from training.ensembles import (apply_meta, fit_members, fit_meta, soft_vote,
                                     tune_weights)

    tr_pos = np.arange(0, block["train_end"])
    tr_pos = subset(tr_pos, ds.labelled, stride)
    ev_pos = np.arange(block["eval_start"], block["eval_end"])
    ev_pos = ev_pos[ev_pos < len(ds)]
    ev_lab = ev_pos[ds.labelled[ev_pos]]
    if len(tr_pos) < 300 or len(ev_lab) < 50:
        return None
    X = np.array(ds.X[:, cols], order="C")
    members = spec["members"]

    probs_ev = fit_members(X[tr_pos], ds.y[tr_pos], X[ev_lab], members, champ_params,
                           seed=seed, n_jobs=n_jobs)
    info = {"members": members}

    mode = spec.get("mode", "soft")
    if mode == "soft" and spec.get("weights", "equal") == "equal":
        proba = soft_vote(probs_ev)
        info["weights"] = [1.0 / len(members)] * len(members)
    else:
        # need OOF rows to learn weights / meta-model: use a coarser training subsample so
        # the inner protocol stays affordable
        inner_stride = stride * 2
        tr_inner = subset(np.arange(0, block["train_end"]), ds.labelled, inner_stride)
        tr_sorted, oof = _inner_oof(ds, X, tr_inner, members, champ_params, seed, n_jobs=n_jobs)
        if oof is None:
            proba = soft_vote(probs_ev)
            info["fallback"] = "no inner OOF"
        else:
            y_inner = ds.y[tr_sorted]
            valid = np.isfinite(oof).all(axis=(0, 2))
            oof_v = oof[:, valid, :]
            y_v = y_inner[valid]
            if mode == "stack":
                meta = fit_meta(oof_v, y_v, seed=seed)
                proba = apply_meta(meta, probs_ev)
                info["meta"] = "logistic"
            else:
                w = tune_weights(oof_v, y_v, seed=seed)
                proba = soft_vote(probs_ev, w)
                info["weights"] = w.tolist()
            info["oof_rows"] = int(valid.sum())
    return {"proba": proba, "y": ds.y[ev_lab], "pos": ev_lab, "info": info}


def fit_variant_on_block(ds, cols, params, block, variant, seed, stride, n_jobs=2):
    tr_pos = np.arange(0, block["train_end"])
    tr_pos = subset(tr_pos, ds.labelled, stride)
    ev_pos = np.arange(block["eval_start"], block["eval_end"])
    ev_pos = ev_pos[ev_pos < len(ds)]
    ev_lab = ev_pos[ds.labelled[ev_pos]]
    if len(tr_pos) < 300 or len(ev_lab) < 50:
        return None
    X = np.array(ds.X[:, cols], order="C")
    sw = None
    if variant.get("weights") == "ldp":
        sw = weights_for_positions(ds.df, tr_pos, horizon=HORIZON, half_life=max(1000, len(ds) // 4))
    if variant.get("resample") == "downsample_zero":
        rng = np.random.default_rng(seed)
        zero = np.flatnonzero(ds.y[tr_pos] == 0)
        keep = np.sort(np.concatenate([
            np.flatnonzero(ds.y[tr_pos] != 0),
            rng.choice(zero, size=int(0.5 * len(zero)), replace=False)]))
        tr_pos = tr_pos[keep]
        if sw is not None:
            sw = sw[keep]
    proba, _, _ = core.fit_predict(
        X[tr_pos], ds.y[tr_pos], X[ev_lab], params, seed=seed, n_jobs=n_jobs,
        sample_weight=sw, calibrate=variant.get("calibrate"),
        early_stopping=variant.get("params", {}).get("early_stopping"),
        light=1.0,
    )
    return {"proba": proba, "y": ds.y[ev_lab], "pos": ev_lab}


# ---------------------------------------------------------------------------------
# applying a decision rule fitted on the *other* blocks
# ---------------------------------------------------------------------------------
def score_variant(preds: list, decision: str, seed=0) -> list:
    """Leave-one-block-out decision fitting; returns one metrics dict per block.

    ``training.decisions`` rules (metric-aligned offsets, per-class thresholds, meta-labeling
    filter) are fitted on the *other* blocks' out-of-sample probabilities and applied to the
    held-out block, so the rule never sees the labels it is scored on.
    """
    from training import decisions as rules

    out = []
    K = len(preds)
    for k in range(K):
        others = [j for j in range(K) if j != k]
        p_oof = np.concatenate([preds[j]["proba"] for j in others])
        y_oof = np.concatenate([preds[j]["y"] for j in others])
        if decision in rules.KINDS and decision not in ("identity", "argmax", "overall"):
            spec = rules.fit(p_oof, y_oof, decision, seed=seed)
            pred = rules.apply(preds[k]["proba"], spec["kind"], spec)
            m = metrics.evaluate(preds[k]["y"], pred)
            m["coverage"] = rules.coverage(pred)
            out.append(m)
        else:
            spec = core.fit_decision(p_oof, y_oof, decision, seed=seed)
            pred = core.apply_decision(preds[k]["proba"], spec)
            out.append(metrics.evaluate(preds[k]["y"], pred))
    return out


def _nested_columns(ds, cols, block, variant, seed, stride):
    """Re-derive a small column set from *this block's training rows only*."""
    from training.selection_stability import select_nested_columns

    tr = np.arange(0, block["train_end"])
    tr = subset(tr, ds.labelled, stride)
    X = np.array(ds.X[np.ix_(tr, cols)], order="C")
    res = select_nested_columns(X, ds.y[tr], [ds.names[i] for i in cols],
                                n_iter=variant.get("ss_iter", 20),
                                frac=variant.get("ss_frac", 0.5),
                                threshold=variant.get("ss_threshold", 0.6),
                                cap=variant.get("ss_cap", 25), seed=seed + block["index"])
    keep = [c for c in res["columns"] if c in set(ds.names)]
    idx = [ds.names.index(c) for c in keep] or list(cols)
    return idx, res


def run_variant(ds, cols, params, variant, blocks, seed=0, stride=1, n_jobs=2,
                champion_params=None):
    preds = []
    nested = {}
    is_ens = bool(variant.get("members"))
    for b in blocks:
        t0 = time.time()
        block_cols = cols
        if variant.get("nested_selection"):
            block_cols, sel = _nested_columns(ds, cols, b, variant, seed, stride)
            nested[int(b["index"])] = {"n_columns": len(block_cols),
                                       "columns": [ds.names[i] for i in block_cols]}
        if is_ens:
            r = fit_ensemble_on_block(ds, block_cols, b, variant, champion_params or params,
                                      seed, stride, n_jobs)
        else:
            r = fit_variant_on_block(ds, block_cols, params, b, variant, seed, stride, n_jobs)
        if r is None:
            continue
        r["seconds"] = time.time() - t0
        preds.append(r)
    if not preds:
        return None
    per_block = score_variant(preds, variant.get("decision", "offset"), seed)
    infos = [p["info"] for p in preds if p.get("info")]
    agg = infos[0].copy() if infos else None
    if agg and any("weights" in i for i in infos):
        m = len(agg["members"])
        agg["weights_mean"] = [float(np.mean([i.get("weights", [np.nan] * m)[k] for i in infos]))
                               for k in range(m)]
    out = {"preds": preds, "per_block": per_block, "info": agg}
    if nested:
        out["nested"] = nested
    return out


# ---------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------
def paired_stats(a: np.ndarray, b: np.ndarray, n_boot=10000, seed=0) -> dict:
    """Paired difference stats for score(a) - score(b) across blocks."""
    from scipy import stats as st

    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    res = {"mean_diff": float(d.mean()), "n_blocks": int(n),
           "win_rate": float(np.mean(d > 0))}
    if n >= 3:
        t = st.ttest_rel(a, b)
        res["t_stat"] = float(t.statistic)
        res["t_p"] = float(t.pvalue)
    if n >= 6:
        w = st.wilcoxon(a, b)
        res["wilcoxon_p"] = float(w.pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    boots = d[idx].mean(axis=1)
    res["ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return res


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni correction over a family of comparisons."""
    items = [(k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj = [min(1.0, (m - i) * p) for i, (_, p) in enumerate(items)]
    for i in range(m - 2, -1, -1):          # enforce monotonicity (step-down Holm)
        adj[i] = min(adj[i], adj[i + 1])
    return {k: float(a) for (k, _), a in zip(items, adj)}


def bootstrap_ci(values, n_boot=10000, seed=0) -> list:
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    boots = v[idx].mean(axis=1)
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


# ---------------------------------------------------------------------------------
# data-driven column sets (parsimony experiments)
# ---------------------------------------------------------------------------------
def derive_column_sets(ds, champion_columns, prune_at=0.9, top_k=30, seed=0) -> dict:
    """Collinearity-pruned and importance-stable column subsets of the champion set."""
    names = ds.names
    idx = [names.index(c) for c in champion_columns]
    X = np.array(ds.X[:, idx], dtype=np.float64)
    lab = ds.labelled
    Xl = X[lab]
    with np.errstate(all="ignore"):
        C = np.corrcoef(np.nan_to_num(Xl, nan=0.0).T)
    C = np.nan_to_num(C, nan=0.0)
    keep, dropped = [], []
    for i in range(len(idx)):
        if all(abs(C[i, j]) <= prune_at for j in keep):
            keep.append(i)
        else:
            dropped.append((champion_columns[i], champion_columns[keep[int(np.argmax([abs(C[i, j]) for j in keep]))]]))
    pruned = [champion_columns[i] for i in keep]

    # importance stability: fit the champion on a few contiguous halves and keep features
    # whose gain-normalised importance stays high in both
    from training import core as _core
    params = load_champion_champion_params(ds)
    halves = [(0, len(ds) // 2), (len(ds) // 2, len(ds))]
    imps = []
    for a, b in halves:
        pos = np.arange(a, b)
        pos = pos[ds.labelled[pos]]
        if len(pos) < 500:
            continue
        try:
            _, pipe, _ = _core.fit_predict(X[pos], ds.y[pos], X[pos][:5], params,
                                           seed=seed, calibrate=None)
            est = pipe
            while hasattr(est, "steps"):
                est = est.steps[-1][1]
            if not hasattr(est, "feature_importances_"):
                break
            imps.append(np.asarray(est.feature_importances_, dtype=float))
        except Exception:  # noqa: BLE001
            break
    if len(imps) != 2:                      # HGB has no feature_importances_: rank by
        # single-column permutation on the *champion* columns only (60, not 223)
        imps = _importance_rankings(ds, X[:, keep] if keep else X, params, seed)
    if len(imps) >= 2 and all(i.shape == imps[0].shape for i in imps):
        stack = np.vstack([i / max(np.abs(i).sum(), 1e-9) for i in imps])
        stab = stack.mean(axis=0) - stack.std(axis=0)
        order = np.argsort(-stab)
        stable = [champion_columns[j] for j in order[:top_k]]
    else:
        stable = pruned[:top_k]
    return {
        "collinear_pruned": pruned,
        "stable_top30": stable,
        "dropped_collinear": [{"dropped": d, "kept_instead": k} for d, k in dropped],
        "importance_runs": len(imps),
    }


def _importance_rankings(ds, X, params, seed, n_folds=2, n_perm=2):
    """Model-agnostic importance ranking by *single-column permutation* of a fitted model.

    One model is fitted per fold, then each column of the validation slice is shuffled and
    the drop in the official score is recorded.  Cost is ``1 + n_perm * n_columns``
    *predictions* per fold (no refits), which is what makes this affordable for HGB, which
    exposes no ``feature_importances_``.  Normalised rankings from several folds give the
    stability measure used to build ``stable_top30``.
    """
    out = []
    n = len(ds)
    cuts = [(n // 3, 2 * n // 3), (2 * n // 3, n)]
    rng = np.random.default_rng(seed)
    for a, b in cuts[:n_folds]:
        pos = np.arange(a, b)
        pos = pos[ds.labelled[pos]]
        if len(pos) < 500:
            continue
        y = ds.y[pos]
        k = min(2000, len(pos) // 4)
        Xtr, Xva, yva = X[pos], X[pos][-k:], y[-k:]
        proba, _, _ = core.fit_predict(Xtr, y, Xva, params, seed=seed, calibrate=None)
        base = metrics.score_variants(yva, core.decide(proba, np.zeros(3)))["score_mean"]
        imp = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            drops = []
            for _ in range(n_perm):
                Xp = Xva.copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                p, _, _ = core.fit_predict(Xtr, y, Xp, params, seed=seed, calibrate=None)
                drops.append(base - metrics.score_variants(
                    yva, core.decide(p, np.zeros(3)))["score_mean"])
            imp[j] = float(np.mean(drops))
        out.append(imp)
    return out


def load_champion_champion_params(ds):
    import os as _os
    path = _os.path.join(REPORTS, "champion_columns.json")
    if _os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)["params"]
    return dict(core.DEFAULTS)


# ---------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------
DERIVED_PATH = os.path.join(REPORTS, "derived_columns.json")


def load_or_build_derived(ds, champion_columns, seed=0, rebuild=False) -> dict:
    """Column subsets derived from the data, cached (the derivation costs minutes)."""
    if os.path.exists(DERIVED_PATH) and not rebuild:
        with open(DERIVED_PATH, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        if all(c in set(ds.names) for c in d["collinear_pruned"] + d["stable_top30"]):
            return d
    d = derive_column_sets(ds, champion_columns, seed=seed)
    with open(DERIVED_PATH, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=2, default=float)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--purge", type=int, default=600)
    ap.add_argument("--purges", default=None,
                    help="comma list of purge sizes to test for leakage sensitivity")
    ap.add_argument("--embargo", type=int, default=0,
                    help="extra rows dropped after each evaluation block")
    ap.add_argument("--variants", default="all")
    ap.add_argument("--reference", default="champion")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--rebuild-derived", action="store_true",
                    help="recompute the collinearity-pruned / importance-stable column sets")
    ap.add_argument("--out", default=os.path.join(REPORTS, "evaluation.json"))
    args = ap.parse_args(argv)

    ds = build_dataset(args.data)
    champ = load_champion(args.data)
    champion_columns = champ["columns"] or list(ds.names)
    champion_params = champ["params"]

    derived = load_or_build_derived(ds, champion_columns, seed=args.seed,
                                    rebuild=args.rebuild_derived)
    names = args.variants
    variant_names = variants.names() if names == "all" else [v.strip() for v in names.split(",")]
    blocks = block_layout(len(ds), args.blocks, args.purge, embargo=args.embargo)
    print(f"data: {len(ds)} rows, {len(ds.names)} features; champion columns {len(champion_columns)}")
    print(f"blocks: {len(blocks)} (search region only, purge {args.purge}); "
          f"train subsample stride {args.stride}")
    for b in blocks:
        print(f"  block {b['index']}: train [0..{b['train_end']}] eval [{b['eval_start']}..{b['eval_end']}]")
    print()

    results = {}
    t_start = time.time()
    for name in variant_names:
        try:
            v = variants.get(name, ds, champion_columns, derived)
            if v["columns"] == "all":
                v["columns"] = list(ds.names)
            params = variants.params_for(v, champion_params)
            cols = [ds.names.index(c) for c in v["columns"]]
        except Exception as exc:  # noqa: BLE001
            print(f"skip {name}: {exc}")
            continue
        t0 = time.time()
        out = run_variant(ds, cols, params, v, blocks, seed=args.seed, stride=args.stride,
                          champion_params=champion_params)
        if out is None:
            print(f"{name:<22} could not be evaluated")
            continue
        scores = np.array([m["score_mean"] for m in out["per_block"]])
        aucs = np.array([m["auc"] for m in out["per_block"]])
        f1s = np.array([m["macro_f1"] for m in out["per_block"]])
        results[name] = {
            "columns": len(v["columns"]), "note": v.get("note", ""),
            "decision": v.get("decision"), "calibrate": v.get("calibrate"),
            "weights": v.get("weights"), "params": {k: v for k, v in params.items()},
            "per_block": [{k: m.get(k) for k in ("score_mean", "auc", "macro_f1", "mcc",
                                                  "score_product", "balanced_accuracy",
                                                  "coverage")}
                          for m in out["per_block"]],
            "score_mean": float(scores.mean()), "score_std": float(scores.std(ddof=1)),
            "auc_mean": float(aucs.mean()), "f1_mean": float(f1s.mean()),
            "mcc_mean": float(np.mean([m["mcc"] for m in out["per_block"]])),
            "balacc_mean": float(np.mean([m["balanced_accuracy"] for m in out["per_block"]])),
            "coverage_mean": float(np.mean([m.get("coverage", np.nan)
                                            for m in out["per_block"]])),
            "seconds": time.time() - t0,
        }
        if out.get("info"):
            results[name]["info"] = out["info"]
        if out.get("nested"):
            results[name]["nested_selection"] = out["nested"]
            results[name]["n_columns_mean"] = float(np.mean(
                [v["n_columns"] for v in out["nested"].values()]))
        if (out.get("info") or {}).get("weights_mean"):
            print(f"  mean member weights: {[round(w, 2) for w in out['info']['weights_mean']]}",
                  flush=True)
        print(f"{name:<22} score {scores.mean():.4f} +- {scores.std(ddof=1):.4f} | "
              f"AUC {aucs.mean():.4f} | F1 {f1s.mean():.4f} | {len(v['columns'])} cols "
              f"({time.time() - t0:.0f}s)", flush=True)

    # ---- statistics vs the reference ------------------------------------------
    ref = args.reference if args.reference in results else next(iter(results))
    ref_scores = np.array([m["score_mean"] for m in results[ref]["per_block"]])
    stats_out, pvals = {}, {}
    for name, r in results.items():
        if name == ref:
            continue
        s = np.array([m["score_mean"] for m in r["per_block"]])
        st = paired_stats(s, ref_scores, n_boot=args.n_boot, seed=args.seed)
        st["score_mean"] = r["score_mean"]
        st["delta"] = r["score_mean"] - results[ref]["score_mean"]
        stats_out[name] = st
        pvals[name] = st.get("t_p")
    adj = holm(pvals)
    for name, st in stats_out.items():
        st["p_holm"] = adj.get(name)
        st["significant_5pct"] = bool(adj.get(name) is not None and adj[name] < 0.05)

    # ---- purge sensitivity (leakage probe) -------------------------------------
    purge_out = {}
    if args.purges:
        print("\npurge/embargo sensitivity (reference variant, identical evaluation blocks):")
        v = variants.get(args.reference, ds, champion_columns, derived)
        if v["columns"] == "all":
            v["columns"] = list(ds.names)
        params = variants.params_for(v, champion_params)
        cols = [ds.names.index(c) for c in v["columns"]]
        base_layout = block_layout(len(ds), args.blocks, args.purge)
        for p in [int(x) for x in args.purges.split(",")]:
            # keep the evaluation rows fixed; only the training cut moves with the purge
            bl = [dict(b, train_end=b["eval_start"] - p) for b in base_layout]
            out = run_variant(ds, cols, params, v, bl, seed=args.seed, stride=args.stride,
                              champion_params=champion_params)
            if out is None:
                continue
            s = np.array([m["score_mean"] for m in out["per_block"]])
            ref_scores = np.array([m["score_mean"] for m in results[ref]["per_block"]])
            st = paired_stats(s, ref_scores, n_boot=args.n_boot, seed=args.seed)
            purge_out[p] = {"score_mean": float(s.mean()), "score_std": float(s.std(ddof=1)),
                            "auc_mean": float(np.mean([m["auc"] for m in out["per_block"]])),
                            "delta_vs_purge": float(s.mean() - ref_scores.mean()),
                            "t_p": st.get("t_p"),
                            "n_train_mean": float(np.mean([b["train_end"] for b in bl])),
                            "per_block": [{k: m[k] for k in ("score_mean", "auc", "macro_f1")}
                                          for m in out["per_block"]]}
            print(f"  purge {p:>4} (embargo {args.embargo}): score {s.mean():.4f} +- {s.std(ddof=1):.4f} "
                  f"delta {purge_out[p]['delta_vs_purge']:+.4f} p={st.get('t_p', float('nan')):.3f}")

    payload = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": os.path.abspath(args.data), "rows": int(len(ds)),
        "blocks": len(blocks), "purge": args.purge, "embargo": args.embargo, "stride": args.stride,
        "reference": ref, "variants": results, "comparisons": stats_out,
        "bootstrap_ci": {n: bootstrap_ci([m["score_mean"] for m in r["per_block"]],
                                         n_boot=args.n_boot, seed=args.seed)
                         for n, r in results.items()},
        "purge_sensitivity": purge_out,
        "derived": {"collinear_pruned_n": len(derived["collinear_pruned"]),
                    "stable_top30_n": len(derived["stable_top30"]),
                    "collinear_dropped": derived["dropped_collinear"]},
        "seconds": time.time() - t_start,
    }
    os.makedirs(REPORTS, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=float)

    print("\n| variant | cols | score | delta vs ref | 95% CI of delta | p (t) | p (Holm) | win rate |")
    print("|---|---|---|---|---|---|---|---|")
    print(f"| **{ref}** | {results[ref]['columns']} | {results[ref]['score_mean']:.4f} | — | — | — | — | — |")
    for name, st in sorted(stats_out.items(), key=lambda kv: -kv[1]["delta"]):
        ci = st.get("ci95", [float("nan")] * 2)
        p_t = st.get("t_p")
        p_h = st.get("p_holm")
        p_t = float("nan") if p_t is None else p_t      # identical variant -> undefined t-test
        p_h = float("nan") if p_h is None else p_h
        print(f"| {name} | {results[name]['columns']} | {st['score_mean']:.4f} | "
              f"{st['delta']:+.4f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
              f"{p_t:.3f} | {p_h:.3f} | {st['win_rate']:.2f} |")
    print(f"\nwrote {args.out} ({payload['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
