"""Ensembles: soft voting (equal / OOF-tuned weights) and leakage-safe stacking.

Members
-------
An ensemble is a list of member specs.  Each spec is a normal variant-shaped dict with
``params``; the ``columns`` of the ensemble are used for *all* members (so the comparison
isolates the modelling change, not the feature set).

Leakage discipline
------------------
Every ensemble operation that learns something (weights, a meta-model) is fitted on
**out-of-fold predictions produced inside the training rows only**:

    outer block k  ->  train rows T_k (all rows before the purge gap)
                       split T_k into J inner folds by time
                       for each inner fold j: fit member on T_k \\ fold_j, predict fold_j
                       => OOF predictions for T_k, never for the evaluation block

The weights / meta-model learn from those OOF rows and are then applied to the members'
predictions on block k, which no fitting step has ever seen.  This is the nested protocol
the review asks for; nothing from the evaluation block enters the meta-model.

Stacking meta-learner: multinomial logistic regression on the concatenated member
probabilities (3 per member) plus the ensemble mean probability, trained on OOF rows with
class weights.  Kept deliberately tiny so it cannot overfit 8 blocks of meta-data.
"""

from __future__ import annotations

import numpy as np

from training import core

__all__ = ["ENSEMBLES", "member_params", "fit_members", "soft_vote", "tune_weights",
           "fit_meta", "apply_meta", "diversity"]


# ---------------------------------------------------------------------------------
# member definitions
# ---------------------------------------------------------------------------------
def _hgb(champ_params):
    return {**core.DEFAULTS, **champ_params, "model": "hgb"}


def _lgbm(champ_params, **over):
    p = {**core.DEFAULTS, **champ_params, "model": "lgbm"}
    p.update(over)
    return p


def _extra(champ_params, n=300, depth=14, leaf=10, max_features=0.25):
    p = {**core.DEFAULTS, **champ_params, "model": "extra", "n_estimators": n,
         "max_depth": depth, "min_leaf": leaf, "max_features": max_features}
    return p


def _extra_light(champ_params, n=120, depth=11, leaf=25, max_features=0.15):
    """Shrunken ExtraTrees: ~10x smaller artifact, ~5x faster than the default member."""
    return _extra(champ_params, n=n, depth=depth, leaf=leaf, max_features=max_features)


def _rf(champ_params, n=300, depth=14, leaf=10, max_features=0.2):
    p = {**core.DEFAULTS, **champ_params, "model": "rf", "n_estimators": n,
         "max_depth": depth, "min_leaf": leaf, "max_features": max_features}
    return p


def _hgb_alt(champ_params, **over):
    """Second HGBM with deliberately different capacity — cheap, sklearn-only diversity."""
    p = {**core.DEFAULTS, **champ_params, "model": "hgb"}
    p.update({"learning_rate": 0.03, "max_depth": 4, "max_leaf_nodes": 8,
              "min_leaf": 40, "reg_lambda": 1.0, "n_estimators": 150})
    p.update(over)
    return p


def _logit(champ_params):
    return {**core.DEFAULTS, **champ_params, "model": "logit", "reg_lambda": 1.0}


#: name -> list of member params builders (each takes the champion params)
ENSEMBLES = {
    "ens_hgb_lgbm": dict(members=["hgb", "lgbm"], mode="soft", weights="equal",
                         note="HGBM + LightGBM, equal-weight probability average"),
    "ens_hgb_lgbm_w": dict(members=["hgb", "lgbm"], mode="soft", weights="oof",
                           note="HGBM + LightGBM, weight tuned on inner OOF rows"),
    "ens_hgb_extra": dict(members=["hgb", "extra"], mode="soft", weights="equal",
                          note="HGBM + ExtraTrees, equal-weight probability average"),
    "ens_hgb_extra_w": dict(members=["hgb", "extra"], mode="soft", weights="oof",
                            note="HGBM + ExtraTrees, weight tuned on inner OOF rows"),
    "ens_hgb_lgbm_extra": dict(members=["hgb", "lgbm", "extra"], mode="soft", weights="equal",
                               note="HGBM + LightGBM + ExtraTrees, equal-weight average"),
    "ens_hgb_rf_extra": dict(members=["hgb", "rf", "extra"], mode="soft", weights="equal",
                             note="sklearn-only 3-model ensemble (no LightGBM)"),
    "ens_stack_hgb_extra": dict(members=["hgb", "extra"], mode="stack",
                                note="stacking: logistic meta-model on inner OOF probabilities"),
    "ens_stack_hgb_lgbm": dict(members=["hgb", "lgbm"], mode="stack",
                               note="stacking: logistic meta-model, HGBM + LightGBM"),
    "ens_stack_hgb_lgbm_extra": dict(members=["hgb", "lgbm", "extra"], mode="stack",
                                     note="stacking over three members"),
    "ens_hgb_alt": dict(members=["hgb", "hgb_alt"], mode="soft", weights="equal",
                        note="HGBM at champion capacity + a shallow HGBM (sklearn only)"),
    "ens_hgb_alt_extra": dict(members=["hgb", "hgb_alt", "extra"], mode="soft", weights="equal",
                              note="three sklearn members, equal weights"),
    "ens_hgb_alt_w": dict(members=["hgb", "hgb_alt"], mode="soft", weights="oof",
                          note="HGBM pair with OOF-tuned weight"),
    "ens_stack_hgb_alt": dict(members=["hgb", "hgb_alt"], mode="stack",
                              note="stacking over the two HGBM capacities"),
    "ens_logit_hgb_extra": dict(members=["hgb", "logit", "extra"], mode="soft", weights="equal",
                                note="linear + HGBM + ExtraTrees, equal weights"),
    "ens_logit_hgb": dict(members=["hgb", "logit"], mode="soft", weights="equal",
                          note="HGBM + multinomial logistic, equal weights (tiny artifacts)"),
    "ens_logit_hgb_w": dict(members=["hgb", "logit"], mode="soft", weights="oof",
                            note="HGBM + logistic, member weight tuned on inner OOF rows"),
    "ens_logit_hgb_alt_w": dict(members=["hgb", "hgb_alt", "logit"], mode="soft", weights="oof",
                                note="two HGBM capacities + logistic, OOF-tuned weights"),
    "ens_logit_hgb_light": dict(members=["hgb", "logit", "extra_light"], mode="soft",
                                weights="equal",
                                note="HGBM + logistic + shrunken ExtraTrees (budget-safe)"),
    "ens_hgb_light": dict(members=["hgb", "extra_light"], mode="soft", weights="equal",
                          note="HGBM + shrunken ExtraTrees"),
    "ens_logit_hgb_alt": dict(members=["hgb", "hgb_alt", "logit"], mode="soft", weights="equal",
                              note="two HGBM capacities + logistic"),
    "ens_hgb_hgb_seed": dict(members=["hgb", "hgb_seed"], mode="soft", weights="equal",
                             note="control: two HGBM runs differing only by seed (low diversity)"),
}


def member_params(name: str, champ_params: dict) -> dict:
    """Concrete hyper-parameters for one member name."""
    if name == "hgb":
        return _hgb(champ_params)
    if name == "hgb_seed":
        return _hgb(champ_params)
    if name == "hgb_alt":
        return _hgb_alt(champ_params)
    if name == "lgbm":
        return _lgbm(champ_params)
    if name == "extra":
        return _extra(champ_params)
    if name == "extra_light":
        return _extra_light(champ_params)
    if name == "rf":
        return _rf(champ_params)
    if name == "logit":
        return _logit(champ_params)
    raise KeyError(f"unknown member {name!r}")


# ---------------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------------
def fit_members(Xtr, ytr, Xev, members, champ_params, seed=0, n_jobs=2, calibrate=None):
    """Fit each member on the same rows, return the stack of probabilities (m, n, 3)."""
    probs = []
    for i, m in enumerate(members):
        params = member_params(m, champ_params)
        s = seed + (7 if m == "hgb_seed" else 0)
        p, _, _ = core.fit_predict(Xtr, ytr, Xev, params, seed=s, n_jobs=n_jobs, calibrate=calibrate)
        probs.append(p)
    return np.stack(probs, axis=0)


def soft_vote(probs: np.ndarray, weights=None) -> np.ndarray:
    """Weighted probability average; weights default to uniform and are renormalised."""
    if weights is None:
        return probs.mean(axis=0)
    w = np.asarray(weights, dtype=float)
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        w = np.ones(len(w))
    w = w / w.sum()
    return np.tensordot(w, probs, axes=(0, 0))


# ---------------------------------------------------------------------------------
# weight tuning on OOF rows (never on the evaluation block)
# ---------------------------------------------------------------------------------
def tune_weights(oof_probs: np.ndarray, y: np.ndarray, step=0.1, seed=0) -> np.ndarray:
    """Grid-search convex weights that maximise the official score on OOF rows."""
    from ea_sdk import metrics

    m = oof_probs.shape[0]
    if m == 1:
        return np.ones(1)
    grid = np.arange(0.0, 1.0001, step)
    best_w, best_s = np.ones(m) / m, -1.0
    if m == 2:
        for w0 in grid:
            w = np.array([w0, 1 - w0])
            if w.sum() <= 0:
                continue
            pred = core.decide(soft_vote(oof_probs, w), np.zeros(3))
            s = metrics.score_variants(y, pred)["score_mean"]
            if s > best_s:
                best_w, best_s = w, s
    else:
        # coordinate ascent over a simplex grid (cheap, deterministic)
        w = np.ones(m) / m
        for _ in range(3):
            for i in range(m):
                for v in grid[::2]:
                    cand = w.copy()
                    cand[i] = v
                    if cand.sum() <= 0:
                        continue
                    pred = core.decide(soft_vote(oof_probs, cand), np.zeros(3))
                    s = metrics.score_variants(y, pred)["score_mean"]
                    if s > best_s:
                        best_w, best_s = cand.copy(), s
                w = best_w.copy()
    return np.asarray(best_w, dtype=float)


# ---------------------------------------------------------------------------------
# stacking: logistic meta-learner on OOF probabilities
# ---------------------------------------------------------------------------------
def fit_meta(oof_probs: np.ndarray, y: np.ndarray, seed=0):
    """Fit the meta-learner on OOF member probabilities (features = all class probs)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    Z = _meta_features(oof_probs)
    scaler = StandardScaler().fit(Z)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5,
                            random_state=seed)
    lr.fit(scaler.transform(Z), y)
    return {"scaler": scaler, "model": lr, "classes": np.asarray(lr.classes_)}


def _meta_features(probs: np.ndarray) -> np.ndarray:
    """Member probabilities (flattened) + their mean + agreement/dispersion terms."""
    m = probs.shape[0]
    flat = np.concatenate([probs[i] for i in range(m)], axis=1)
    mean = probs.mean(axis=0)
    disp = probs.std(axis=0)
    return np.concatenate([flat, mean, disp], axis=1)


def apply_meta(meta: dict, probs: np.ndarray) -> np.ndarray:
    """Meta-model probabilities on member probabilities, ordered (-1, 0, 1)."""
    Z = meta["scaler"].transform(_meta_features(probs))
    p = meta["model"].predict_proba(Z)
    out = np.full((probs.shape[1], 3), 1e-9)
    for k, c in enumerate(meta["classes"]):
        out[:, int(np.searchsorted(np.asarray(core.LABELS), int(c)))] = p[:, k]
    return out


# ---------------------------------------------------------------------------------
# diversity diagnostics
# ---------------------------------------------------------------------------------
def diversity(probs: np.ndarray, y: np.ndarray, names=None) -> dict:
    """Pairwise probability correlation, disagreement rate and error complementarity."""
    m = probs.shape[0]
    names = names or [f"m{i}" for i in range(m)]
    preds = np.stack([core.decide(probs[i], np.zeros(3)) for i in range(m)], axis=0)
    pairs = []
    from ea_sdk import metrics

    for i in range(m):
        for j in range(i + 1, m):
            a, b = probs[i], probs[j]
            corr = float(np.mean([np.corrcoef(a[:, k], b[:, k])[0, 1]
                                  for k in range(3) if np.std(a[:, k]) > 0 and np.std(b[:, k]) > 0]))
            dis = float(np.mean(preds[i] != preds[j]))
            right_i = preds[i] == y
            right_j = preds[j] == y
            both_wrong = float(np.mean(~right_i & ~right_j))
            complement = float(np.mean(right_i & ~right_j) + np.mean(~right_i & right_j))
            pairs.append({
                "pair": f"{names[i]}|{names[j]}", "prob_corr": corr,
                "disagreement": dis, "both_wrong": both_wrong,
                "complementarity": complement,
                "score_i": float(metrics.score_variants(y, preds[i])["score_mean"]),
                "score_j": float(metrics.score_variants(y, preds[j])["score_mean"]),
            })
    return {"pairs": pairs,
            "member_scores": {names[i]: float(metrics.score_variants(y, preds[i])["score_mean"])
                              for i in range(m)}}
