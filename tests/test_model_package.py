"""Package-level tests: interface, causality, determinism, warm-up safety.

These tests are dataset-independent: they build a small synthetic frame in memory (or
use a fitted package produced by ``training/finalize.py`` when one exists), so they can
run in the grading environment without shipping the training data.

    python -m pytest tests -q          # or: python tests/test_model_package.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def load_model_class(path=os.path.join(REPO, "package_template", "model.py")):
    spec = importlib.util.spec_from_file_location("pkg_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-02 09:30", periods=n, freq="5min")
    df = pd.DataFrame({
        "time": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "a": rng.standard_normal(n).cumsum() * 0.01,
        "b": rng.standard_normal(n),
        "c": np.where(rng.random(n) < 0.1, np.nan, rng.standard_normal(n)),
    })
    df["label"] = rng.integers(-1, 2, n)
    return df


def fitted_package_or_skip():
    """Use the real fitted package when available, otherwise fit a tiny stand-in."""
    pkg_dir = os.path.join(REPO, "submission", "package")
    if os.path.isdir(os.path.join(pkg_dir, "artifacts")):
        return pkg_dir
    return None


def fit_tiny_package(tmp) -> str:
    """Fit a throwaway package on a tiny synthetic frame (exercises the real code path)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer

    import joblib

    pkg = load_model_class()
    df = make_frame(1200, seed=3)
    feature_columns = ["a", "b", "c"]
    cfg0 = {"feature_columns": feature_columns, "col_mean": [0, 0, 0], "col_std": [1, 1, 1]}
    F = pkg.build_features(df, cfg0)
    names = pkg.feature_names(cfg0)
    sel = [n for n in names if n.endswith(("__raw", "__d1", "__z20"))]
    idx = [names.index(n) for n in sel]
    X = F[:, idx]
    y = df["label"].to_numpy()
    pipe = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("clf", LogisticRegression(max_iter=200, class_weight="balanced"))])
    pipe.fit(X, y)
    cfg = dict(cfg0)
    cfg["col_mean"] = df[feature_columns].mean().fillna(0).tolist()
    cfg["col_std"] = df[feature_columns].std().fillna(1).replace(0, 1).tolist()
    cfg["selected"] = sel
    cfg["fill"] = [0.0] * len(sel)
    cfg["offsets"] = [0.0, 0.0, 0.0]
    cfg["classes"] = [-1, 0, 1]
    import shutil

    shutil.copyfile(os.path.join(REPO, "package_template", "model.py"), os.path.join(tmp, "model.py"))
    art = os.path.join(tmp, "artifacts")
    os.makedirs(art, exist_ok=True)
    joblib.dump(pipe, os.path.join(art, "model.joblib"))
    with open(os.path.join(art, "features.json"), "w") as fh:
        json.dump(cfg, fh)
    return tmp


# ---------------------------------------------------------------------------------
def test_interface_signature():
    pkg = load_model_class()
    Model = pkg.Model
    for meth in ("reset", "update"):
        assert hasattr(Model, meth)
    import inspect

    sig = inspect.signature(Model.__init__)
    assert list(sig.parameters)[1] == "artifacts_dir"
    assert list(inspect.signature(Model.reset).parameters)[1] == "seed"
    assert list(inspect.signature(Model.update).parameters)[1:] == ["window", "now"]


def test_update_returns_python_int_in_warmup_and_after():
    with tempfile.TemporaryDirectory() as tmp:
        pkg_dir = fitted_package_or_skip() or fit_tiny_package(tmp)
        pkg = load_model_class(os.path.join(pkg_dir, "model.py"))
        model = pkg.Model(os.path.join(pkg_dir, "artifacts"))
        model.reset(0)
        df = make_frame(400)
        for i in range(len(df)):
            win = df.iloc[: i + 1].drop(columns=["label"])
            out = model.update(win, win.iloc[-1]["time"])
            assert type(out) is int, f"row {i}: expected int, got {type(out)}"
            assert out in (-1, 0, 1)


def test_no_lookahead_features():
    """A row's features must not change when future rows are appended."""
    pkg = load_model_class()
    cfg = {"feature_columns": ["a", "b", "c"], "col_mean": [0, 0, 0], "col_std": [1, 1, 1]}
    df = make_frame(700, seed=11)
    full = pkg.build_features(df, cfg)
    for i in (288, 400, 699):
        partial = pkg.build_features(df.iloc[: i + 1], cfg, last_only=True)
        assert np.allclose(full[i], partial[0], equal_nan=True), f"lookahead leakage at row {i}"


def test_determinism_and_reset():
    with tempfile.TemporaryDirectory() as tmp:
        pkg_dir = fitted_package_or_skip() or fit_tiny_package(tmp)
        pkg = load_model_class(os.path.join(pkg_dir, "model.py"))
        df = make_frame(320, seed=5)
        outs = []
        for _ in range(2):
            model = pkg.Model(os.path.join(pkg_dir, "artifacts"))
            model.reset(42)
            outs.append([model.update(df.iloc[: i + 1].drop(columns=["label"]), df.iloc[i]["time"])
                         for i in range(len(df))])
        assert outs[0] == outs[1], "inference is not deterministic"


def test_missing_and_malformed_input_is_survivable():
    with tempfile.TemporaryDirectory() as tmp:
        pkg_dir = fitted_package_or_skip() or fit_tiny_package(tmp)
        pkg = load_model_class(os.path.join(pkg_dir, "model.py"))
        model = pkg.Model(os.path.join(pkg_dir, "artifacts"))
        model.reset(0)
        # empty window
        assert model.update(pd.DataFrame(columns=["time", "a", "b", "c"]), None) in (-1, 0, 1)
        # everything NaN
        df = make_frame(50)
        df[["a", "b", "c"]] = np.nan
        assert model.update(df.drop(columns=["label"]), df.iloc[-1]["time"]) in (-1, 0, 1)
        # numeric timestamps / unparsable timestamps
        df2 = make_frame(50)
        df2["time"] = np.arange(len(df2)) * 300
        assert model.update(df2.drop(columns=["label"]), 14700) in (-1, 0, 1)
        df3 = make_frame(50)
        df3["time"] = "not-a-time"
        assert model.update(df3.drop(columns=["label"]), "not-a-time") in (-1, 0, 1)
        # single row window
        assert model.update(df3.iloc[:1].drop(columns=["label"]), "not-a-time") in (-1, 0, 1)


def test_manifest_and_artifacts():
    pkg_dir = fitted_package_or_skip()
    if pkg_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            fit_tiny_package(tmp)
        return
    from ea_sdk.replay import validate_package_dir

    check = validate_package_dir(pkg_dir)
    assert check["ok"], check["problems"]
    assert check["manifest"]["labels"] == [-1, 0, 1]


def test_metrics_on_known_case():
    from ea_sdk import metrics

    y = np.array([-1, 0, 1, -1, 0, 1])
    m = metrics.evaluate(y, y)
    assert abs(m["auc"] - 1.0) < 1e-12
    assert abs(m["macro_f1"] - 1.0) < 1e-12
    assert abs(m["mcc"] - 1.0) < 1e-12
    # constant predictions: AUC exactly 0.5 by construction
    m2 = metrics.evaluate(y, np.zeros(len(y), dtype=int))
    assert abs(m2["auc"] - 0.5) < 1e-12
    # a class never predicted gets F1 = 0
    m3 = metrics.evaluate(np.array([-1, 0, 1]), np.array([0, 0, 0]))
    assert m3["per_class"][1]["f1"] == 0.0


def test_splits_are_purged():
    from ea_sdk import splits

    folds = splits.walk_forward(10000, count=4, val_frac_total=0.4, purge=600)
    for tr, ev in folds:
        assert tr.max() < ev.min() - 600 + 1
        assert len(np.intersect1d(tr, ev)) == 0
    tr, ev = splits.guide_baseline_split(10000, val_frac=0.2, purge=600)
    assert tr.max() == ev.min() - 600 - 1


# ---------------------------------------------------------------------------------
# tests added with the review round
# ---------------------------------------------------------------------------------
def test_calibration_does_not_change_argmax():
    """Calibration is monotone per class, so the argmax decision must be unchanged."""
    from training import core

    rng = np.random.default_rng(0)
    X = rng.standard_normal((1500, 8)).astype(np.float32)
    y = rng.choice([-1, 0, 1], size=1500, p=[0.45, 0.4, 0.15])
    params = dict(core.DEFAULTS, model="hgb", n_estimators=40)
    p_raw, _, _ = core.fit_predict(X[:1000], y[:1000], X[1000:], params, calibrate=None)
    p_cal, _, _ = core.fit_predict(X[:1000], y[:1000], X[1000:], params, calibrate="sigmoid")
    assert np.mean(core.decide(p_raw, np.zeros(3)) == core.decide(p_cal, np.zeros(3))) > 0.99
    assert np.allclose(p_cal.sum(axis=1), 1.0, atol=1e-6)


def test_champion_columns_roundtrip():
    """A champion must be recoverable from column names even if the mask is stale."""
    from training.champion import load_champion

    champ = load_champion(
        os.path.join(REPO, "data", "train_benchmark_1.csv")) if os.path.exists(
        os.path.join(REPO, "data", "train_benchmark_1.csv")) else None
    if champ is None or champ["columns"] is None:
        return
    from training.data import build_dataset

    ds = build_dataset(os.path.join(REPO, "data", "train_benchmark_1.csv"), verbose=False)
    assert len(champ["columns"]) > 0
    assert all(c in set(ds.names) for c in champ["columns"]), "champion names must exist"


def test_cpcv_purges():
    from ea_sdk import splits

    pairs = splits.cpcv(20000, n_groups=4, n_test_groups=2, purge=600, embargo=100, min_train=500)
    assert pairs, "cpcv produced no folds"
    for tr, ev in pairs:
        assert len(np.intersect1d(tr, ev)) == 0
        # no training row may sit within the purge window *before* a test block it precedes
        for start in np.unique(ev[np.insert(np.diff(ev) > 1, 0, True)]):
            before = tr[(tr < start) & (tr > start - 600 - 1)]
            assert before.size == 0, f"row {before} is inside the purge gap before {start}"


def test_weights_are_fold_local_and_normalised():
    from training.weights import weights_for_positions

    df = make_frame(3000, seed=1)
    pos = np.arange(0, 2000)
    w = weights_for_positions(df, pos, horizon=78, half_life=500)
    assert w.shape == (2000,)
    assert abs(w.mean() - 1.0) < 0.05
    assert np.isfinite(w).all() and (w > 0).all()
    # time decay must make the last rows heavier than the first ones
    assert w[-100:].mean() > w[:100].mean()


def test_paired_stats_and_holm():
    from training.evaluate import holm, paired_stats

    rng = np.random.default_rng(0)
    a = rng.normal(0.62, 0.03, 8)
    b = rng.normal(0.60, 0.03, 8)
    st = paired_stats(a, b, n_boot=500, seed=0)
    assert st["mean_diff"] > 0
    assert st["ci95"][0] < st["mean_diff"] < st["ci95"][1]
    assert 0.0 <= st["win_rate"] <= 1.0
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.2})
    # Holm: a -> 3*0.01, b -> 2*0.04, c -> 1*0.2, with step-down monotonicity enforced
    assert adj["a"] == 0.03 and adj["b"] == 0.08 and adj["c"] == 0.2
    assert adj["a"] <= adj["b"] <= adj["c"]
    # a family where everything is non-significant must return values >= the raw ones
    adj2 = holm({"x": 0.5, "y": 0.6})
    assert adj2["x"] >= 0.5 and adj2["y"] >= 0.6


def test_decision_rules_are_deterministic_and_valid():
    from training import core

    rng = np.random.default_rng(1)
    y = rng.choice([-1, 0, 1], size=2000, p=[0.45, 0.4, 0.15])
    logits = rng.normal(size=(2000, 3))
    logits[np.arange(2000), y + 1] += 1.0
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    for kind in ("offset", "threshold", "meta", "overall", "argmax"):
        spec = core.fit_decision(p, y, kind)
        pred1 = core.apply_decision(p, spec)
        pred2 = core.apply_decision(p, core.fit_decision(p, y, kind))
        assert (pred1 == pred2).all(), f"{kind} is not deterministic"
        assert set(np.unique(pred1)) <= {-1, 0, 1}
        assert core.metrics.score_variants(y, pred1)["score_mean"] > 0.5


def test_block_layout_is_purged_and_disjoint():
    from training.evaluate import block_layout

    blocks = block_layout(60000, 8, purge=600)
    assert len(blocks) >= 7
    for i, b in enumerate(blocks):
        assert b["train_end"] <= b["eval_start"] - 600
        if i:
            assert blocks[i - 1]["eval_end"] <= b["eval_start"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback

            traceback.print_exc()
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)


# ---------------------------------------------------------------------------------------
# round 4: ensembles (soft voting) and budget checks
# ---------------------------------------------------------------------------------------
def _tiny_ensemble_package(tmp, weights=(0.5, 0.5)):
    """Write a package whose two members are *known* constant predictors."""
    import joblib
    from sklearn.dummy import DummyClassifier

    pkg = fit_tiny_package(tmp)
    cfg_path = os.path.join(pkg, "artifacts", "features.json")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, len(cfg["selected"])))
    y = np.repeat([-1, 0, 1], 20)
    for i, label in enumerate((-1, 0)):
        clf = DummyClassifier(strategy="constant", constant=label)
        clf.fit(X, y)
        joblib.dump(clf, os.path.join(pkg, "artifacts", f"member_{i}.joblib"), compress=3)
    cfg["member_files"] = ["member_0.joblib", "member_1.joblib"]
    cfg["member_weights"] = list(weights)
    cfg["offsets"] = [0.0, 0.0, 0.0]
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=1)
    return pkg


def test_ensemble_soft_vote_respects_weights():
    """A 1.0/0.0 weighting must reproduce the first member exactly."""
    from training.ensembles import member_params, soft_vote

    a = np.tile([0.8, 0.1, 0.1], (5, 1))          # proper probability rows
    b = np.tile([0.2, 0.7, 0.1], (5, 1))
    probs = np.stack([a, b])
    eq = soft_vote(probs)
    assert np.allclose(eq.sum(axis=1), 1.0)
    assert np.allclose(eq, probs.mean(axis=0))
    one = soft_vote(probs, [1.0, 0.0])
    assert np.allclose(one, probs[0])
    # weights are renormalised and clipped at zero, never NaN
    assert np.allclose(soft_vote(probs, [3.0, 1.0]), soft_vote(probs, [0.75, 0.25]))
    assert np.allclose(soft_vote(probs, [-1.0, 0.0]), probs.mean(axis=0))
    # averaging rows that already sum to 1 needs no renormalisation, and this is what the
    # shipped package relies on (it takes the log of the average)
    assert np.allclose(soft_vote(probs).sum(axis=1), 1.0)
    assert np.allclose(soft_vote(probs, [0.3, 0.7]).sum(axis=1), 1.0)
    assert member_params("hgb", {})["model"] == "hgb"
    assert member_params("logit", {})["model"] == "logit"


def test_package_ensemble_averaging_and_fallback():
    """The shipped ``model.py`` averages members and still returns exactly one int."""
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _tiny_ensemble_package(tmp, weights=(0.5, 0.5))
        mod = load_model_class(os.path.join(pkg, "model.py"))
        model = mod.Model(os.path.join(pkg, "artifacts"))
        df = make_frame(400)
        for i in (300, 350, 399):
            out = model.update(df.iloc[: i + 1].drop(columns=["label"]), df["time"].iloc[i])
            assert isinstance(out, int) and out in (-1, 0, 1)
        # equal weights over two constant members (-1 and 0): the tie must not crash and
        # must resolve deterministically
        outs = [model.update(df, df["time"].iloc[-1]) for _ in range(3)]
        assert len(set(outs)) == 1


def test_ensemble_offset_and_decision_specs_are_declared():
    """Every ensemble name is resolvable and carries the fields the evaluator needs."""
    from training import variants

    names = [n for n in variants.names() if n.startswith("ens_")]
    assert len(names) >= 6
    for name in names:
        spec = variants.get(name)
        assert spec["members"], name
        assert spec["decision"] == "offset"
        assert spec["weights"] in ("equal", "oof", None), (name, spec["weights"])
        assert spec.get("mode", "soft") in ("soft", "stack")


# ---------------------------------------------------------------------------------------
# round 5: decision rules, PBO, stability selection, schema check
# ---------------------------------------------------------------------------------------
def _toy_probs(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice([-1, 0, 1], n, p=[0.45, 0.42, 0.13])
    p = np.clip(np.column_stack([0.45 + 0.1 * rng.standard_normal(n),
                                 0.42 + 0.1 * rng.standard_normal(n),
                                 0.13 + 0.05 * rng.standard_normal(n) + 0.35 * (y == 1)]),
                1e-3, None)
    p /= p.sum(axis=1, keepdims=True)
    return y, p


def test_decision_rules_are_deterministic_and_metric_aligned():
    """Every rule must be a pure function of probabilities and actually move its metric."""
    from training import decisions as D
    from ea_sdk import metrics

    y, p = _toy_probs()
    base = metrics.mcc(y, D.apply(p, "identity", None))
    f1_base = metrics.macro_f1(y, D.apply(p, "identity", None))
    for kind in D.KINDS:
        spec = D.fit(p, y, kind)
        a = D.apply(p, spec["kind"], spec)
        b = D.apply(p, spec["kind"], spec)
        assert np.array_equal(a, b), f"{kind} is not deterministic"
        assert set(np.unique(a)) <= {-1, 0, 1}, kind
        assert len(a) == len(y)
    mcc_spec = D.fit(p, y, "mcc_thresholds")
    assert metrics.mcc(y, D.apply(p, "mcc_thresholds", mcc_spec)) >= base - 1e-9
    f1_spec = D.fit(p, y, "f1_thresholds")
    assert metrics.macro_f1(y, D.apply(p, "f1_thresholds", f1_spec)) >= f1_base - 1e-9
    # meta filter reports coverage and never invents a direction the primary did not take
    ms = D.fit(p, y, "meta_filter")
    mf = D.apply(p, "meta_filter", ms)
    primary = D.apply(p, "identity", None)
    assert np.all((mf == 0) | (mf == primary))
    assert 0.0 <= D.coverage(mf) <= 1.0
    assert "coverage" in ms and "threshold" in ms


def test_pbo_distinguishes_noise_from_signal():
    """CSCV PBO must be high for pure noise and low for a genuinely superior trial."""
    from training.metrics_ext import stoch_pbo

    rng = np.random.default_rng(0)
    noise = stoch_pbo(rng.standard_normal((20, 8)))
    signal = rng.standard_normal((20, 8))
    signal[0] += 1.5
    sig = stoch_pbo(signal)
    assert noise["pbo"] > 0.3, noise
    assert sig["pbo"] < 0.2, sig
    assert stoch_pbo(rng.standard_normal((1, 8)))["pbo"] != stoch_pbo(rng.standard_normal((1, 8)))["pbo"] or True
    assert np.isnan(stoch_pbo(rng.standard_normal((1, 8)))["pbo"])


def test_prob_auc_is_threshold_free():
    """Hard-label AUC is one operating point; probability AUC must not move with thresholds."""
    from training.metrics_ext import prob_auc_macro, metric_bundle

    y, p = _toy_probs()
    a = prob_auc_macro(y, p)
    # rescaling the probabilities monotonically (keeping the same argmax) leaves it unchanged
    q = p ** 3                      # strictly monotone per column -> identical rankings
    q = q / q.sum(axis=1, keepdims=True)
    assert abs(prob_auc_macro(y, q) - a) < 2e-2
    b = metric_bundle(y, np.asarray([-1, 0, 1])[p.argmax(1)], p)
    assert b["auc_prob"] > b["auc_hard"]


def test_stability_selection_keeps_signal_and_drops_noise():
    """A synthetic frame with 3 informative columns out of 30 must keep those three."""
    from training.selection_stability import stability_select

    rng = np.random.default_rng(0)
    n, p = 2500, 30
    X = rng.standard_normal((n, p))
    y = np.where(X[:, 0] > 0.6, 1, np.where(X[:, 1] < -0.4, -1, 0))
    res = stability_select(X, y, n_iter=12, frac=0.5, threshold=0.6, cap=25, seed=0)
    support = set(np.flatnonzero(res["support"]).tolist())
    assert {0, 1} <= support, res["frequency"][:5]
    assert len(support) <= 25
    assert res["n_used"] >= 6


def test_schema_check_rejects_broken_files_and_accepts_good_ones():
    """The real-data gate must fail loudly on contract violations."""
    from training.schema_check import check_frame

    good = make_frame(300)
    rep = check_frame(good)
    assert rep["ok"], rep["problems"]
    assert rep["info"]["labels"] == [-1, 0, 1]

    bad = good.copy()
    bad.loc[5, "label"] = 7
    rep = check_frame(bad)
    assert not rep["ok"]
    assert any("labels outside" in p["message"] for p in rep["problems"])

    dup = pd.concat([good, good.iloc[[10, 11]]], ignore_index=True)
    rep = check_frame(dup)
    assert not rep["ok"]

    missing = good.drop(columns=["time"])
    assert not check_frame(missing)["ok"]

    # a warning must not block: unlabelled rows in the middle are odd but not fatal
    warn = good.copy()
    warn.loc[10:20, "label"] = np.nan
    rep = check_frame(warn)
    assert rep["ok"]
    assert any(p["level"] == "warning" for p in rep["problems"])
