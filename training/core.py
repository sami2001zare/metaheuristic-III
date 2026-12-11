"""Model zoo, fitted preprocessing and the hard-label decision rule.

Everything here is *offline* code: it trains estimators, tunes the class decision rule
on validation data and writes the artifacts the shipped ``model.py`` loads.

Deployment constraint (guide, section 3): only ``numpy``, ``pandas``, ``scikit-learn``,
``scipy``, ``joblib``, ``threadpoolctl``, ``python-dateutil``, ``pytz`` and ``tzdata``
are pre-installed, and the ZIP must stay under 200 MB.  A new ``xgboost`` /
``lightgbm`` wheel would have to be downloaded at build time and is large, so the
**shippable zoo is sklearn-only**: logistic regression, RandomForest, ExtraTrees and
HistGradientBoosting (sklearn's LightGBM-style histogram GBDT).  ``xgb``/``lgbm`` are
available in ``EXTENDED_ZOO`` for research comparisons on this machine only and are
never written into the package.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize

from ea_sdk import metrics

warnings.filterwarnings("ignore")

LABELS = (-1, 0, 1)
SHIPPABLE_ZOO = ("logit", "rf", "extra", "hgb")
EXTENDED_ZOO = ("xgb", "lgbm")
#: zoo used for the *search*.  ``rf`` is the same family as ``extra`` but ~10x slower to
#: fit at these feature counts, so the GA spends its budget on the cheap-to-evaluate
#: families and RF is still benchmarked head-to-head in ``training/experiments.py``.
SEARCH_ZOO = ("logit", "extra", "hgb")

# ---------------------------------------------------------------------------------
# search space: name -> (kind, low, high)  kind in {int, float, cat}
# ---------------------------------------------------------------------------------
SEARCH_SPACE = {
    "model": ("cat", SHIPPABLE_ZOO),
    "n_estimators": ("int", 100, 700),
    "max_depth": ("int", 3, 18),
    "learning_rate": ("float", 0.01, 0.3),        # log-sampled
    "subsample": ("float", 0.5, 1.0),
    "colsample": ("float", 0.3, 1.0),
    "min_leaf": ("int", 2, 60),                    # min_samples_leaf / min_child_weight
    "reg_lambda": ("float", 0.0, 10.0),            # log-ish
    "max_features": ("float", 0.03, 0.25),         # RF/ET feature sampling (fraction)
}

DEFAULTS = {
    "model": "rf",
    "n_estimators": 300,
    "max_depth": 10,
    "learning_rate": 0.08,
    "subsample": 0.8,
    "colsample": 0.6,
    "min_leaf": 10,
    "reg_lambda": 1.0,
    "max_features": 0.08,
}


def sample_params(rng: np.random.Generator, model: str | None = None) -> dict:
    p = {}
    for k, spec in SEARCH_SPACE.items():
        kind = spec[0]
        if kind == "cat":
            p[k] = model or spec[1][int(rng.integers(len(spec[1])))]
        elif kind == "int":
            p[k] = int(rng.integers(spec[1], spec[2] + 1))
        elif kind == "float":
            p[k] = float(rng.uniform(spec[1], spec[2]))
    # log-uniform for the two scale-like hyper-parameters
    p["learning_rate"] = float(np.exp(rng.uniform(np.log(0.01), np.log(0.3))))
    p["reg_lambda"] = float(np.exp(rng.uniform(np.log(1e-3), np.log(10.0))))
    return p


# ---------------------------------------------------------------------------------
# fitted preprocessing
# ---------------------------------------------------------------------------------
# Only *picklable sklearn built-ins* go into the shipped artifact - a custom class
# would require its defining module at unpickle time inside the grading sandbox.
def make_pipeline(est, scale: bool):
    """``SimpleImputer(median)`` [+ ``StandardScaler``] + estimator, as one pipeline."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", est))
    return Pipeline(steps)


# ---------------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------------
def make_estimator(params: dict, seed: int, n_jobs: int = 2, light: float = 1.0):
    """Build an unfitted estimator.  ``light`` shrinks the ensemble (search-time only)."""
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    model = params["model"]
    kw = dict(n_jobs=n_jobs, random_state=seed)
    n_est = max(60, int(round(int(params["n_estimators"]) * light)))
    if model == "logit":
        return LogisticRegression(
            C=float(np.clip(params.get("reg_lambda", 1.0), 1e-3, 50)),
            class_weight="balanced",
            max_iter=300,
            tol=1e-3,
            random_state=seed,
        )
    if model in ("rf", "extra"):
        cls = RandomForestClassifier if model == "rf" else ExtraTreesClassifier
        return cls(
            n_estimators=n_est,
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_leaf"]),
            max_features=float(np.clip(params["max_features"], 0.02, 1.0)),
            class_weight="balanced_subsample",
            bootstrap=(model == "rf"),
            **kw,
        )
    if model == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=n_est,
            max_depth=int(min(params["max_depth"], 12)),
            learning_rate=float(params["learning_rate"]),
            max_leaf_nodes=int(params.get("max_leaf_nodes")
                               or np.clip(2 ** min(params["max_depth"], 6), 8, 63)),
            min_samples_leaf=int(params["min_leaf"]),
            l2_regularization=float(params["reg_lambda"]),
            class_weight="balanced",
            max_bins=128,
            early_stopping=False,
            random_state=seed,
        )
    if model == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=n_est,
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample"]),
            min_child_weight=float(params["min_leaf"]),
            reg_lambda=float(params["reg_lambda"]),
            tree_method="hist",
            objective="multi:softprob",
            num_class=3,
            n_jobs=n_jobs,
            random_state=seed,
            verbosity=0,
        )
    if model == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=n_est,
            num_leaves=int(params.get("num_leaves")
                           or np.clip(2 ** min(params["max_depth"], 7), 8, 127)),
            max_depth=int(params["max_depth"]) if params.get("max_depth") else -1,
            learning_rate=float(params["learning_rate"]),
            subsample=float(params["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(params["colsample"]),
            min_child_samples=int(params["min_leaf"]),
            reg_lambda=float(params["reg_lambda"]),
            reg_alpha=float(params.get("reg_alpha", 0.0)),
            max_bin=int(params.get("max_bin", 255)),
            class_weight=params.get("lgb_class_weight", "balanced"),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
            deterministic=True,
            force_row_wise=True,
        )
    raise ValueError(f"unknown model {model!r}")


# ---------------------------------------------------------------------------------
# fit / predict
# ---------------------------------------------------------------------------------
def _maybe_calibrate(pipe, X, y, method: str, seed: int, fit_kw: dict):
    """Wrap the fitted pipeline in ``CalibratedClassifierCV`` (prefit, cv='prefit').

    Calibration maps the raw scores to probabilities; on its own it cannot change an
    ``argmax`` decision, but it makes the *offsets* (per-class thresholds) mean the same
    thing across folds and models, which is what the decision re-weighting needs.
    """
    from sklearn.calibration import CalibratedClassifierCV

    try:
        cal = CalibratedClassifierCV(pipe, method=method, cv="prefit")
        cal.fit(X, y, **fit_kw)
        return cal
    except Exception:  # noqa: BLE001 - calibration is an enhancement, never a hard failure
        return pipe


def _final_step(pipe):
    return pipe.steps[-1][1]


def _set_threads(est, n_jobs: int):
    for attr in ("n_jobs", "nthread", "num_threads"):
        if hasattr(est, attr):
            try:
                setattr(est, attr, n_jobs)
            except Exception:  # noqa: BLE001
                pass


def fit_predict(Xtr, ytr, Xev, params: dict, seed: int = 0, n_jobs: int = 2,
                balanced: bool = True, light: float = 1.0, sample_weight=None,
                calibrate: str | None = "sigmoid", early_stopping: str | None = None,
                ) -> tuple:
    """Fit on ``(Xtr, ytr)``; return ``(proba_eval (n,3), pipeline, imputer_fill)``.

    ``proba_eval`` columns are ordered (-1, 0, 1); the pipeline is the complete
    artifact (imputation + optional scaling + estimator).  NaN handling is fitted on
    ``Xtr`` only.
    """
    scale = params["model"] == "logit"
    est = make_estimator(params, seed=seed, n_jobs=n_jobs, light=light)

    # optional per-variant class weighting (the review asks for HGB class_weight explicitly)
    cw = params.get("class_weight", "unchanged")
    if cw != "unchanged" and hasattr(est, "class_weight"):
        setattr(est, "class_weight", cw)
    if params["model"] in EXTENDED_ZOO:
        # xgboost/lightgbm were fitted on label+1 -> map probabilities back in proba_classes
        pass

    # optional early stopping on the *tail of the training rows*.  sklearn's
    # validation_fraction uses the last rows of whatever it is given, which is exactly the
    # chronological behaviour we want, and it never sees the evaluation block.
    if early_stopping == "inner" and params["model"] == "hgb":
        est.early_stopping = True
        est.validation_fraction = 0.15
        est.n_iter_no_change = 20

    ytr_fit = (np.asarray(ytr) + 1).astype(int) if params["model"] in EXTENDED_ZOO else np.asarray(ytr)
    fit_kw = {}
    if sample_weight is not None:
        sw = np.asarray(sample_weight, dtype=float)
        if sw.shape[0] == len(ytr_fit) and np.isfinite(sw).all():
            fit_kw["clf__sample_weight"] = sw
    pipe = make_pipeline(est, scale=scale)
    pipe.fit(Xtr, ytr_fit, **fit_kw)
    if calibrate:
        pipe = _maybe_calibrate(pipe, Xtr, ytr_fit, calibrate, seed, fit_kw)

    proba = np.full((len(Xev), 3), 1e-9)
    p = pipe.predict_proba(Xev)
    classes = np.asarray(proba_classes(pipe), dtype=int)
    for k, c in enumerate(classes):
        proba[:, int(np.searchsorted(np.asarray(LABELS), int(c)))] = p[:, k]
    try:
        fill = pipe.named_steps["impute"].statistics_
        fill = np.where(np.isfinite(fill), fill, 0.0)
    except Exception:  # noqa: BLE001
        fill = np.zeros(Xtr.shape[1])
    return proba, pipe, fill


def proba_classes(pipe) -> np.ndarray:
    """Class labels in the order of ``predict_proba`` columns, mapped to {-1, 0, 1}."""
    est = pipe
    while hasattr(est, "calibrated_classifiers_"):
        est = est.calibrated_classifiers_[0].estimator
    while hasattr(est, "steps"):
        est = est.steps[-1][1]
    classes = np.asarray(getattr(est, "classes_", LABELS), dtype=int)
    # xgboost/lightgbm were fitted on label+1
    if classes.min() >= 0 and classes.max() >= 2 and set(np.unique(classes)) <= {0, 1, 2}:
        classes = classes - 1
    return np.sort(classes)


def decide(proba: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Hard labels: ``argmax_k log p_k + offset_k`` (offsets = class prior-shift)."""
    logits = np.log(np.clip(proba, 1e-12, None)) + np.asarray(offsets, dtype=float).reshape(1, 3)
    return np.asarray(LABELS)[np.argmax(logits, axis=1)]


def fit_offsets(proba: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Tune the 3 class offsets on validation data to maximise the official score.

    ``score = (macro OVR AUC + macro F1) / 2`` on hard labels.  Offset 0 is fixed
    (only differences matter), so the search is 2-dimensional; we run a coarse grid
    followed by Nelder-Mead restarts, seeded deterministically.
    """
    if len(y) == 0:
        return np.zeros(3)

    def objective(z):
        off = np.array([z[0], z[1], 0.0])
        pred = decide(proba, off)
        s = metrics.score_variants(y, pred)
        return -(s["score_mean"] + 0.05 * metrics.mcc(y, pred))   # score first, MCC nudges ties

    best, best_val = np.zeros(2), objective(np.zeros(2))
    grid = np.linspace(-1.5, 1.5, 7)
    for a in grid:
        for b in grid:
            v = objective(np.array([a, b]))
            if v < best_val:
                best, best_val = np.array([a, b]), v
    res = minimize(objective, best, method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400})
    z = res.x if res.fun < best_val else best
    return np.array([z[0], z[1], 0.0])


# ---------------------------------------------------------------------------------
# one fold
# ---------------------------------------------------------------------------------
def fold_train_eval(X, y, train_pos, eval_pos, params: dict, seed: int = 0,
                    tune_offsets: bool = True, n_jobs: int = 2, val_tail: float = 0.25,
                    balanced: bool = True, light: float = 1.0,
                    sample_weight=None, calibrate: str | None = "sigmoid",
                    decision: str = "offset", resample: str | None = None,
                    early_stopping: str | None = None) -> dict:
    """Train on ``train_pos``, evaluate on ``eval_pos`` with purged offset tuning.

    The offset search uses the last ``val_tail`` share of the *training* rows (never
    the evaluation block), so the reported fold metrics stay honest.
    """
    train_pos = np.asarray(train_pos)
    eval_pos = np.asarray(eval_pos)
    offsets = np.zeros(3)
    thresholds = np.full(3, 1.0 / 3.0)
    spec = {"kind": "offset", "offset": [0.0, 0.0, 0.0]}
    if tune_offsets and len(train_pos) > 500:
        cut = int(len(train_pos) * (1 - val_tail))
        inner_tr, inner_va = train_pos[:cut], train_pos[cut:]
        sw_in = None if sample_weight is None else np.asarray(sample_weight)[:cut]
        # out-of-fold scores for the tuning rows: no in-sample inflation
        p_va = oof_predict(X, y, inner_tr, inner_va, params, seed=seed, n_jobs=n_jobs,
                           sample_weight=sw_in, calibrate=calibrate, light=light)
        spec = fit_decision(p_va, y[inner_va], "offset" if decision == "offset" else decision,
                            seed=seed)
        offsets = np.asarray(spec.get("offset", [0.0, 0.0, 0.0]), dtype=float)
        thresholds = np.asarray(spec.get("thresholds", [1 / 3] * 3), dtype=float)

    tr_fit, sw_fit = train_pos, sample_weight
    if resample == "downsample_zero":
        rng = np.random.default_rng(seed)
        zero = np.flatnonzero(y[train_pos] == 0)
        keep_zero = rng.choice(zero, size=int(0.5 * len(zero)), replace=False)
        keep = np.sort(np.concatenate([np.flatnonzero(y[train_pos] != 0), keep_zero]))
        tr_fit = train_pos[keep]
        if sample_weight is not None:
            sw_fit = np.asarray(sample_weight)[keep]

    proba, pipe, fill = fit_predict(X[tr_fit], y[tr_fit], X[eval_pos], params, seed=seed,
                                    n_jobs=n_jobs, balanced=balanced, light=light,
                                    sample_weight=sw_fit, calibrate=calibrate,
                                    early_stopping=early_stopping)
    pred = apply_decision(proba, spec)
    met = metrics.evaluate(y[eval_pos], pred)
    met["offsets"] = offsets.tolist()
    met["thresholds"] = thresholds.tolist()
    met["decision"] = decision
    met["decision_spec"] = spec
    met["proba"] = proba
    met["pred"] = pred
    met["eval_pos"] = eval_pos
    met["train_size"] = int(len(train_pos))
    return met, pipe, fill


def aggregate(fold_metrics: list) -> dict:
    """Mean/std of the score components across folds (the GA fitness)."""
    keys = ("auc", "macro_f1", "score_mean", "score_product", "score_hmean", "mcc", "balanced_accuracy")
    out = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        out[k] = float(np.mean(vals))
        out[k + "_std"] = float(np.std(vals))
    out["n_folds"] = len(fold_metrics)
    return out


# ---------------------------------------------------------------------------------
# out-of-fold predictions (for threshold tuning that never sees in-sample scores)
# ---------------------------------------------------------------------------------
def oof_predict(X, y, train_pos, eval_pos, params: dict, seed: int = 0, n_jobs: int = 2,
                folds: int = 3, sample_weight: np.ndarray | None = None,
                calibrate: str | None = "sigmoid", light: float = 1.0) -> np.ndarray:
    """Out-of-fold probabilities for ``eval_pos``.

    The evaluation rows are split into ``folds`` consecutive chunks; each chunk is predicted
    by a model fitted on ``train_pos`` plus the *other* chunks.  Chunks are separated from
    their in-fold training data by nothing but the row gap implied by the fold layout, so we
    keep the caller's purged ``train_pos`` untouched and simply never let a chunk be
    predicted by a model that saw it.
    """
    eval_pos = np.asarray(eval_pos, dtype=int)
    train_pos = np.asarray(train_pos, dtype=int)
    proba = np.full((len(eval_pos), 3), np.nan)
    if len(eval_pos) == 0:
        return proba
    chunks = np.array_split(np.arange(len(eval_pos)), max(2, int(folds)))
    sw_all = None
    if sample_weight is not None:
        sw_all = np.asarray(sample_weight, dtype=float)
    for i, chunk_idx in enumerate(chunks):
        held = eval_pos[chunk_idx]
        other = np.concatenate([c for j, c in enumerate(chunks) if j != i]) if len(chunks) > 1 else np.array([], dtype=int)
        fit_pos = np.concatenate([train_pos, eval_pos[other]])
        sw = sw_all[: len(train_pos)] if sw_all is not None else None
        if sw is not None and len(other):
            sw = np.concatenate([sw, np.ones(len(eval_pos[other]))])
        p, _, _ = fit_predict(X[fit_pos], y[fit_pos], X[held], params, seed=seed + i,
                              n_jobs=n_jobs, sample_weight=sw, calibrate=calibrate, light=light)
        proba[chunk_idx] = p
    return proba


def binary_offset_decision(proba: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """One-vs-rest thresholding with a fallback: predict c only if ``p_c > T_c``.

    This is the alternative decision rule from the review: instead of a single argmax with
    log-prior offsets, each class gets its own threshold.  If no class clears its threshold
    (or several do), fall back to the best margin ``p_c - T_c``, which is continuous in the
    probabilities and therefore stable under small changes in calibration.
    """
    proba = np.asarray(proba, dtype=float)
    T = np.asarray(thresholds, dtype=float).reshape(1, 3)
    margin = proba - T
    return np.asarray(LABELS)[np.argmax(margin, axis=1)]


def fit_thresholds(proba: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Per-class thresholds maximising the official score on OOF probabilities."""
    if len(y) == 0:
        return np.full(3, 1.0 / 3.0)

    def objective(T):
        pred = binary_offset_decision(proba, T)
        return -(metrics.score_variants(y, pred)["score_mean"] + 0.05 * metrics.mcc(y, pred))

    base = np.full(3, 1.0 / 3.0)
    best, best_val = base, objective(base)
    for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        v = objective(np.full(3, t))
        if v < best_val:
            best, best_val = np.full(3, t), v
    res = minimize(objective, best, method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 600})
    if res.fun < best_val:
        best = np.clip(res.x, 0.01, 0.99)
    return np.asarray(best, dtype=float)


# ---------------------------------------------------------------------------------
# meta-labeling (Lopez de Prado, AFML ch. 3): move/no-move filter x direction
# ---------------------------------------------------------------------------------
def meta_proba(proba: np.ndarray) -> np.ndarray:
    """Split a 3-class distribution into (P(move), P(up | move))."""
    p = np.asarray(proba, dtype=float)
    move = p[:, 0] + p[:, 2]
    up_given_move = np.divide(p[:, 2], move, out=np.full(len(p), 0.5), where=move > 1e-12)
    return move, up_given_move


def decide_meta(proba: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Predict a direction only when the move/no-move filter is confident enough.

    ``offset = (a, 0, b)`` is interpreted as ``log(P(move)/(1-P(move))) + a`` (the side) and
    ``log(p_up/(1-p_up)) + b`` (the direction).  Tuning ``(a, b)`` on out-of-fold data is a
    two-parameter meta-labeling filter.
    """
    p = np.asarray(proba, dtype=float)
    a, b = float(offset[0]), float(offset[2])
    move, up = meta_proba(p)
    move_score = np.log(np.clip(move, 1e-9, 1 - 1e-9) / np.clip(1 - move, 1e-9, 1 - 1e-9)) + a
    dir_score = np.log(np.clip(up, 1e-9, 1 - 1e-9) / np.clip(1 - up, 1e-9, 1 - 1e-9)) + b
    take = move_score > 0
    out = np.zeros(len(p), dtype=int)
    out[take & (dir_score > 0)] = 1
    out[take & (dir_score <= 0)] = -1
    return out


def fit_meta_offsets(proba: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Tune the meta-labeling filter ``(a, b)`` on out-of-fold probabilities."""
    if len(y) == 0:
        return np.zeros(3)

    def objective(z):
        pred = decide_meta(proba, np.array([z[0], 0.0, z[1]]))
        s = metrics.score_variants(y, pred)
        return -(s["score_mean"] + 0.05 * metrics.mcc(y, pred))

    best = np.zeros(2)
    best_val = objective(best)
    for a in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0):
        for b in (-1.0, -0.5, 0.0, 0.5, 1.0):
            v = objective(np.array([a, b]))
            if v < best_val:
                best, best_val = np.array([a, b]), v
    res = minimize(objective, best, method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 400})
    z = res.x if res.fun < best_val else best
    return np.array([z[0], 0.0, z[1]])


def decide_overall_threshold(proba: np.ndarray, t: float) -> np.ndarray:
    """Abstain (predict 0) unless the best non-zero class clears an overall threshold.

    ``t`` is the required *margin*: the winner is emitted only if
    ``max(p_{+1}, p_{-1}) >= t * p_0`` - a single knob that trades minor-class recall for
    the F1 of class 0, the "meta-labeling heuristic" from the review.
    """
    p = np.asarray(proba, dtype=float)
    side = np.where(p[:, 2] >= p[:, 0], 1, -1)
    best_side = np.maximum(p[:, 0], p[:, 2])
    emit = best_side >= float(t) * p[:, 1]
    return np.where(emit, side, 0).astype(int)


def fit_overall_threshold(proba: np.ndarray, y: np.ndarray) -> float:
    if len(y) == 0:
        return 1.0
    grid = np.concatenate([np.arange(0.2, 3.01, 0.1), np.arange(3.2, 8.01, 0.4)])
    best, best_val = 1.0, -1e9
    for t in grid:
        s = metrics.score_variants(y, decide_overall_threshold(proba, t))["score_mean"]
        if s > best_val:
            best, best_val = float(t), s
    return best


def fit_decision(proba: np.ndarray, y: np.ndarray, kind: str, seed: int = 0) -> dict:
    """Fit whichever decision rule ``kind`` names; returns a serialisable spec."""
    if kind == "threshold":
        return {"kind": "threshold", "thresholds": fit_thresholds(proba, y, seed).tolist()}
    if kind == "meta":
        return {"kind": "meta", "offset": fit_meta_offsets(proba, y, seed).tolist()}
    if kind == "overall":
        return {"kind": "overall", "t": fit_overall_threshold(proba, y)}
    if kind == "argmax":
        return {"kind": "argmax", "offset": [0.0, 0.0, 0.0]}
    return {"kind": "offset", "offset": fit_offsets(proba, y, seed).tolist()}


def apply_decision(proba: np.ndarray, spec: dict) -> np.ndarray:
    kind = spec.get("kind", "offset")
    if kind == "threshold":
        return binary_offset_decision(proba, np.asarray(spec["thresholds"], dtype=float))
    if kind == "meta":
        return decide_meta(proba, np.asarray(spec["offset"], dtype=float))
    if kind == "overall":
        return decide_overall_threshold(proba, float(spec["t"]))
    if kind == "argmax":
        return np.asarray(LABELS)[np.argmax(np.asarray(proba), axis=1)]
    return decide(proba, np.asarray(spec.get("offset", [0, 0, 0]), dtype=float))
