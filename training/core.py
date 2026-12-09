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
            max_leaf_nodes=int(np.clip(2 ** min(params["max_depth"], 6), 8, 63)),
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
            max_depth=int(params["max_depth"]),
            num_leaves=int(np.clip(2 ** min(params["max_depth"], 7), 8, 127)),
            learning_rate=float(params["learning_rate"]),
            subsample=float(params["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(params["colsample"]),
            min_child_samples=int(params["min_leaf"]),
            reg_lambda=float(params["reg_lambda"]),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"unknown model {model!r}")


# ---------------------------------------------------------------------------------
# fit / predict
# ---------------------------------------------------------------------------------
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
                balanced: bool = True, light: float = 1.0) -> tuple:
    """Fit on ``(Xtr, ytr)``; return ``(proba_eval (n,3), pipeline, imputer_fill)``.

    ``proba_eval`` columns are ordered (-1, 0, 1); the pipeline is the complete
    artifact (imputation + optional scaling + estimator).  NaN handling is fitted on
    ``Xtr`` only.
    """
    scale = params["model"] == "logit"
    est = make_estimator(params, seed=seed, n_jobs=n_jobs, light=light)
    if not balanced:
        for attr in ("class_weight",):
            if hasattr(est, attr):
                setattr(est, attr, None)
    pipe = make_pipeline(est, scale=scale)

    ytr_fit = (np.asarray(ytr) + 1).astype(int) if params["model"] in EXTENDED_ZOO else np.asarray(ytr)
    pipe.fit(Xtr, ytr_fit)

    proba = np.full((len(Xev), 3), 1e-9)
    p = pipe.predict_proba(Xev)
    classes = np.asarray(_final_step(pipe).classes_, dtype=int)
    if params["model"] in EXTENDED_ZOO:
        classes = classes - 1
    for k, c in enumerate(classes):
        proba[:, int(np.searchsorted(np.asarray(LABELS), int(c)))] = p[:, k]
    fill = pipe.named_steps["impute"].statistics_
    fill = np.where(np.isfinite(fill), fill, 0.0)
    return proba, pipe, fill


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
                    balanced: bool = True, light: float = 1.0) -> dict:
    """Train on ``train_pos``, evaluate on ``eval_pos`` with purged offset tuning.

    The offset search uses the last ``val_tail`` share of the *training* rows (never
    the evaluation block), so the reported fold metrics stay honest.
    """
    train_pos = np.asarray(train_pos)
    eval_pos = np.asarray(eval_pos)
    if tune_offsets and len(train_pos) > 500:
        cut = int(len(train_pos) * (1 - val_tail))
        inner_tr, inner_va = train_pos[:cut], train_pos[cut:]
        p_va, _, _ = fit_predict(X[inner_tr], y[inner_tr], X[inner_va], params, seed=seed,
                                 n_jobs=n_jobs, balanced=balanced, light=light)
        offsets = fit_offsets(p_va, y[inner_va], seed=seed)
    else:
        offsets = np.zeros(3)

    proba, pipe, fill = fit_predict(X[train_pos], y[train_pos], X[eval_pos], params, seed=seed,
                                    n_jobs=n_jobs, balanced=balanced, light=light)
    pred = decide(proba, offsets)
    met = metrics.evaluate(y[eval_pos], pred)
    met["offsets"] = offsets.tolist()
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
