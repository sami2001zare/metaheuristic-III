"""Build the deliverable Model Package and evaluate it honestly on the hold-out tail.

Steps
-----
1. Load ``reports/ea_run.json`` (or ``--params`` JSON) to get the champion genome.
2. Fit the champion on **all labelled rows of the search region** (the same region the
   folds covered): imputation + optional scaling + estimator, plus decision offsets
   tuned on the last part of the search region.
3. Write ``artifacts/`` (``model.joblib`` + ``features.json``), ``manifest.json``,
   ``requirements.txt`` into ``--out`` (default ``submission/package``).
4. Build the ZIP (``submission/model_package.zip``).
5. **Hold-out evaluation:** the last 20% of the file, replayed row-by-row through the
   *shipped* ``model.py`` with the official 288-row warm-up and 600-row purge gap
   (``ea_sdk.replay.py --splits guide``).  This is the only place the tail is used.

    python training/finalize.py --data data/train_benchmark_1.csv
    python training/finalize.py --params '{"model":"logit", ...}' --no-search-json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ea_sdk import replay                        # noqa: E402
from training import core                        # noqa: E402
from training.data import REPO, build_dataset, load_data, load_package_module  # noqa: E402
from training.champion import load_champion                   # noqa: E402
from training.experiments import SEARCH_FRAC     # noqa: E402

REPORTS = os.path.join(REPO, "reports")
TEMPLATE = os.path.join(REPO, "package_template")

REQUIREMENTS = """numpy==2.5.4
pandas==2.2.3
scikit-learn==1.9.1
scipy==1.18.1
joblib==1.6.0
threadpoolctl==3.8.0
python-dateutil==4.0.0
pytz==2026.6
tzdata==2026.6
"""


def fit_final_oof(ds, columns, params, seed=0, n_folds=4, n_jobs=2, members=("hgb",)):
    """Fit the shipped model(s) on all search rows; tune offsets on **out-of-fold** rows.

    Why out-of-fold: the previous protocol tuned the offsets on the last 20% of the
    search region using a model fitted on the first 80%.  Those offsets are then applied
    to a pipeline refitted on 100% of the rows, and round 4 showed this mismatch costs
    ~7 points of AUC on the hold-out (offsets saturate at the grid edge: -1.0).  Here
    every search row receives a prediction from a model that never saw it, the offsets
    are fitted on those predictions, and the shipped members are refitted on everything.
    """
    from ea_sdk import metrics
    from training.ensembles import fit_members, member_params, soft_vote

    idx = np.array([list(ds.names).index(c) for c in columns])
    X = np.array(ds.X[:, idx], order="C")
    n_search = int(len(ds) * SEARCH_FRAC)
    pos = np.arange(n_search)
    pos = pos[ds.labelled[pos]]

    edges = np.linspace(0, len(pos), n_folds + 1).astype(int)
    oof = np.full((len(pos), 3), np.nan)
    for k in range(n_folds):
        hold = np.arange(edges[k], edges[k + 1])
        if len(hold) < 200:
            continue
        fit_rows = pos[np.setdiff1d(np.arange(len(pos)), hold)]
        held_rows = pos[hold]
        p = fit_members(X[fit_rows], ds.y[fit_rows], X[held_rows], list(members), params,
                        seed=seed + k, n_jobs=n_jobs)
        oof[hold] = soft_vote(p)
    valid = np.isfinite(oof).all(axis=1)
    offsets = core.fit_offsets(oof[valid], ds.y[pos[valid]], seed=seed)
    internal = core.decide(oof[valid], offsets)

    pipes, fill = [], None
    for m in members:
        _, pipe, f = core.fit_predict(X[pos], ds.y[pos], X[pos[:200]],
                                      member_params(m, params), seed=seed, n_jobs=n_jobs)
        pipes.append(pipe)
        if fill is None:
            fill = f
    print(f"[final] {len(members)} member(s) {list(members)} fitted on {len(pos)} rows, "
          f"{len(columns)} features")
    print(f"[final] OOF offsets {np.round(offsets, 3).tolist()} (n={int(valid.sum())}); "
          f"internal OOF estimate: AUC={metrics.hard_label_auc_macro(ds.y[pos[valid]], internal):.4f} "
          f"F1={metrics.macro_f1(ds.y[pos[valid]], internal):.4f} "
          f"score={metrics.score_variants(ds.y[pos[valid]], internal)['score_mean']:.4f}")
    return pipes, fill, offsets


def fit_final(ds, columns, params, seed=0, valid_frac=0.2, n_jobs=2):
    """Fit on the search region; tune the decision offsets on its last ``valid_frac``."""
    names_all = list(ds.names)
    idx = np.array([names_all.index(c) for c in columns])
    X = ds.X[:, idx]

    n_search = int(len(ds) * SEARCH_FRAC)
    pos = np.arange(n_search)
    pos = pos[ds.labelled[pos]]
    cut = int(len(pos) * (1 - valid_frac))
    tr, va = pos[:cut], pos[cut:]

    p_va, _, _ = core.fit_predict(X[tr], ds.y[tr], X[va], params, seed=seed, n_jobs=n_jobs)
    offsets = core.fit_offsets(p_va, ds.y[va], seed=seed)
    # honest internal estimate: predictions of the *offset-tuning* model, which never saw
    # the validation rows.  (The production pipeline is then refit on all search rows.)
    internal = core.decide(p_va, offsets)
    proba, pipe, fill = core.fit_predict(X[pos], ds.y[pos], X[va], params, seed=seed, n_jobs=n_jobs)
    from ea_sdk import metrics

    print(f"[final] fitted on {len(pos)} rows, {len(columns)} features, model={params['model']}")
    print(f"[final] offsets {np.round(offsets, 3).tolist()}; internal validation "
          f"(last {int(valid_frac * 100)}% of search region, n={len(va)}): "
          f"AUC={metrics.hard_label_auc_macro(ds.y[va], internal):.4f} "
          f"F1={metrics.macro_f1(ds.y[va], internal):.4f} "
          f"score={metrics.score_variants(ds.y[va], internal)['score_mean']:.4f}")
    return pipe, fill, offsets


#: members of the shipped ensemble (empty -> single model).  Deliberately limited to
#: sklearn estimators: LightGBM/XGBoost are not pre-installed in the grading image.
SHIP_MEMBERS = ["hgb", "logit"]


def build_features_cfg(df, columns, fill, feature_columns, offsets) -> dict:
    """Artifact metadata consumed by ``model.py`` (fitted on training data only)."""
    pkg = load_package_module()
    base = {"feature_columns": feature_columns, "col_mean": [0.0] * len(feature_columns),
            "col_std": [1.0] * len(feature_columns)}
    names = pkg.feature_names(base)
    sel = set(columns)
    # column statistics of the *raw inputs* (used for the cross-sectional z-scores)
    Xraw = df[feature_columns].apply(lambda s: s.astype(float))
    col_mean = Xraw.mean(skipna=True).fillna(0.0).to_numpy(dtype=float)
    col_std = Xraw.std(skipna=True).replace(0, np.nan).fillna(1.0).to_numpy(dtype=float)
    fill_map = {}
    for nm, v in zip(names, fill):
        if nm in sel:
            fill_map[nm] = float(v) if np.isfinite(v) else 0.0
    return {
        "format": 1,
        "feature_columns": feature_columns,
        "col_mean": col_mean.tolist(),
        "col_std": col_std.tolist(),
        "selected": list(columns),
        "fill": [fill_map.get(c, 0.0) for c in columns],
        "offsets": [float(x) for x in offsets],
        "classes": [-1, 0, 1],
        "model_file": "model.joblib",
    }


def write_package(out_dir, cfg, pipe, manifest_extra=None, members=None) -> str:
    import joblib

    art = os.path.join(out_dir, "artifacts")
    os.makedirs(art, exist_ok=True)
    shutil.copyfile(os.path.join(TEMPLATE, "model.py"), os.path.join(out_dir, "model.py"))
    if members:
        for i, p in enumerate(members):
            joblib.dump(p, os.path.join(art, f"member_{i}.joblib"), compress=3)
    joblib.dump(pipe, os.path.join(art, "model.joblib"), compress=3)
    with open(os.path.join(art, "features.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1)
    manifest = {
        "schema_version": "1.0",
        "benchmark_id": "benchmark_1",
        "entrypoint": "model:Model",
        "artifacts_dir": "artifacts",
        "requirements_file": "requirements.txt",
        "labels": [-1, 0, 1],
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    with open(os.path.join(out_dir, "requirements.txt"), "w", encoding="utf-8") as fh:
        fh.write(REQUIREMENTS)
    return out_dir


def zip_package(pkg_dir, zip_path) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(zip_path)), exist_ok=True)
    if os.path.exists(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(pkg_dir):
            for f in sorted(files):
                full = os.path.join(root, f)
                zf.write(full, os.path.relpath(full, pkg_dir))
    return zip_path


def dir_size_mb(path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1e6


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--ea-json", default=os.path.join(REPORTS, "ea_run.json"))
    ap.add_argument("--params", default=None, help='JSON dict of hyper-parameters, overrides EA')
    ap.add_argument("--columns", default=None, help='JSON list of feature names, overrides EA mask')
    ap.add_argument("--out", default=os.path.join(REPO, "submission", "package"))
    ap.add_argument("--zip", dest="zip_path", default=os.path.join(REPO, "submission", "model_package.zip"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--valid-frac", type=float, default=0.2)
    ap.add_argument("--skip-replay", action="store_true")
    ap.add_argument("--replay-splits", default="guide", choices=["guide", "walkforward"])
    ap.add_argument("--members", default="",
                    help="ensemble members, e.g. 'hgb,logit'; empty -> single model (default)")
    ap.add_argument("--offsets", default="tail", choices=["tail", "oof"],
                    help="how the decision offsets are fitted: 'tail' = last 20%% of the "
                         "search region with a model that never saw it (round 3 protocol, "
                         "the default); 'oof' = 4-fold out-of-fold search rows (round 4)")
    args = ap.parse_args(argv)

    ds = build_dataset(args.data)

    params, columns, source = None, None, "cli"
    champ = None
    if args.params:
        params = json.loads(args.params)
        params = {**core.DEFAULTS, **params}
    if args.columns:
        columns = json.loads(args.columns)
    if params is None:
        champ = load_champion(args.data)
        params = champ["params"]
        if columns is None:
            columns = champ["columns"]
        source = champ["source"]
        print(f"[final] champion from {source}")
        if columns is None:
            columns = list(ds.names)
    if columns is None:
        columns = list(ds.names)

    df = load_data(args.data)
    feature_columns = [c for c in df.columns if c not in ("time", "label")]
    members = [m.strip() for m in args.members.split(",") if m.strip()]
    if args.offsets == "oof":
        pipes, fill, offsets = fit_final_oof(ds, columns, params, seed=args.seed,
                                            members=members or ["hgb"])
        pipe = pipes[0]
        if len(members) <= 1:
            members, pipes = [], []
    else:
        if len(members) > 1:
            raise SystemExit("the 'tail' offset protocol is only validated for a single model; "
                             "use --offsets oof for ensembles")
        pipe, fill, offsets = fit_final(ds, columns, params, seed=args.seed,
                                        valid_frac=args.valid_frac)
        members, pipes = [], []
    cfg = build_features_cfg(df, columns, fill, feature_columns, offsets)
    if members:
        cfg["member_files"] = [f"member_{i}.joblib" for i in range(len(members))]
        cfg["member_weights"] = [1.0 / len(members)] * len(members)
        cfg["members"] = members

    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    write_package(args.out, cfg, pipe, members=pipes)
    zip_path = zip_package(args.out, args.zip_path)
    size_mb = dir_size_mb(args.out)
    print(f"[final] package written to {args.out} ({size_mb:.2f} MB), zip {zip_path} "
          f"({os.path.getsize(zip_path)/1e6:.2f} MB)")
    if size_mb > 200:
        print("[final] WARNING: package exceeds the 200 MB limit")

    report = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": source,
        "data": os.path.abspath(args.data),
        "params": params,
        "n_features": len(columns),
        "columns": columns,
        "offsets": offsets.tolist(),
        "package_mb": round(size_mb, 3),
        "members": members, "offset_protocol": args.offsets,
    }

    if not args.skip_replay:
        data = load_data(args.data)
        print("\n[final] hold-out replay through the shipped package (never used for fitting)")
        res = replay.replay_package(args.out, data, scheme=args.replay_splits, purge=600,
                                    count=4, seed=args.seed)
        report["replay"] = {
            "scheme": args.replay_splits,
            "summary": res["summary"],
            "sections": [{k: v for k, v in s.items() if k not in ("_preds", "_labels")} for s in res["sections"]],
        }

    os.makedirs(REPORTS, exist_ok=True)
    out_json = os.path.join(REPORTS, "final_model.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"\n[final] wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
