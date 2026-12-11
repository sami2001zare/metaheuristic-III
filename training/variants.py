"""Registry of model variants compared in the statistical evaluation.

Each variant is a fully specified pipeline: feature columns, model config, sample weights,
calibration and decision rule.  Defining them here (rather than inline in a script) means
the same variant can be scored by ``training/evaluate.py``, re-scored on the hold-out, and
promoted to the shipped champion without ever being re-specified.

A variant is a dict:
    name        unique key
    columns     None (champion columns) / "all" / explicit list / a family selector dict
    params      overrides on top of the champion hyper-parameters
    weights     "none" | "ldp"      (Lopez de Prado sample weights, training-time only)
    calibrate   None | "sigmoid" | "isotonic"
    decision    "offset" | "threshold" | "meta"
    note        what the variant tests (goes into the report)
"""

from __future__ import annotations

from training import core

from training.ensembles import ENSEMBLES

__all__ = ["VARIANTS", "get", "names", "resolve_columns", "params_for"]


def resolve_columns(ds, spec, champion_columns):
    """Turn a column spec into a list of feature names."""
    from training.data import family_of

    if spec is None:
        return list(champion_columns)
    if spec == "all":
        return list(ds.names)
    if spec == "champion":
        return list(champion_columns)
    if isinstance(spec, list):
        return [c for c in spec if c in set(ds.names)]
    if isinstance(spec, dict):
        base = list(champion_columns) if spec.get("base", "champion") == "champion" else []
        if spec.get("base") == "all":
            base = list(ds.names)
        drop = set(spec.get("drop_families", ()))
        keep_new = set(spec.get("keep_families", ()))
        out = [c for c in base if family_of(c) not in drop]
        if keep_new:
            out += [c for c in ds.names if family_of(c) in keep_new and c not in out]
        return out
    raise ValueError(f"bad column spec {spec!r}")


VARIANTS: dict = {
    # ---- the shipped configuration ------------------------------------------------
    "champion": dict(columns=None, params={}, weights="none", calibrate=None,
                     decision="offset", note="shipped baseline: argmax + log-prior offsets"),
    # ---- nested (per-block) feature selection, round 5 ---------------------------
    "nested_ss25": dict(columns="champion", params={}, weights="none", calibrate=None,
                        decision="offset", nested_selection=True, ss_cap=25,
                        note="stability selection inside each block's training rows (<=25)"),
    "nested_ss40": dict(columns="champion", params={}, weights="none", calibrate=None,
                        decision="offset", nested_selection=True, ss_cap=40,
                        note="stability selection inside each block's training rows (<=40)"),
    "nested_ss60": dict(columns="champion", params={}, weights="none", calibrate=None,
                        decision="offset", nested_selection=True, ss_cap=60,
                        note="stability selection inside each block's training rows (<=60)"),
    # ---- metric-aligned decision rules (round 5) ---------------------------------
    "champion_f1": dict(columns=None, params={}, weights="none", calibrate=None,
                        decision="f1_thresholds",
                        note="champion probabilities + per-class thresholds fitted for Macro-F1"),
    "champion_mcc": dict(columns=None, params={}, weights="none", calibrate=None,
                         decision="mcc_thresholds",
                         note="champion probabilities + thresholds fitted for MCC"),
    "champion_balacc": dict(columns=None, params={}, weights="none", calibrate=None,
                            decision="balacc_thresholds",
                            note="champion probabilities + thresholds fitted for balanced accuracy"),
    "champion_offmcc": dict(columns=None, params={}, weights="none", calibrate=None,
                            decision="offset_mcc",
                            note="champion probabilities + offsets fitted for MCC"),
    "champion_offbal": dict(columns=None, params={}, weights="none", calibrate=None,
                            decision="offset_balacc",
                            note="champion probabilities + offsets fitted for balanced accuracy"),
    "champion_meta": dict(columns=None, params={}, weights="none", calibrate=None,
                          decision="meta_filter",
                          note="champion + meta-labeling filter (secondary correctness model)"),
    # ---- decision policy ---------------------------------------------------------
    "threshold": dict(columns=None, params={}, weights="none", calibrate="sigmoid",
                      decision="threshold", note="sigmoid calibration + per-class thresholds"),
    "isotonic_threshold": dict(columns=None, params={}, weights="none", calibrate="isotonic",
                               decision="threshold", note="isotonic calibration + thresholds"),
    "meta": dict(columns=None, params={}, weights="none", calibrate="sigmoid",
                 decision="meta", note="meta-labeling: 3-class p * P(move | move) filter"),
    # ---- weighting ---------------------------------------------------------------
    "ldp_weights": dict(columns=None, params={}, weights="ldp", calibrate=None,
                        decision="offset", note="uniqueness x attribution x decay weights"),
    "class_weight": dict(columns=None, params={"class_weight": "balanced"}, weights="none",
                         calibrate=None, decision="offset",
                         note="explicit balanced class weights on HGB"),
    "no_class_weight": dict(columns=None, params={"class_weight": None}, weights="none",
                            calibrate=None, decision="offset",
                            note="HGB without class weighting"),
    "downsample_zero": dict(columns=None, params={}, weights="none", calibrate=None,
                            decision="offset", resample="downsample_zero",
                            note="drop 50 % of class-0 training rows each fold"),
    # ---- feature sets ------------------------------------------------------------
    "all_features": dict(columns="all", params={}, weights="none", calibrate=None,
                         decision="offset", note="all 223 causal features"),
    "with_new_families": dict(columns={"base": "champion",
                                       "keep_families": ("voln", "vol", "regime")},
                              params={}, weights="none", calibrate=None, decision="offset",
                              note="champion columns + volatility/regime families"),
    "old_families_only": dict(columns={"base": "champion", "drop_families": ("voln", "vol", "regime")},
                              params={}, weights="none", calibrate=None, decision="offset",
                              note="champion columns only (control for the row above)"),
    "with_new_tuned": dict(columns={"base": "champion",
                                    "keep_families": ("voln", "vol", "regime")},
                           params={"learning_rate": 0.06, "max_leaf_nodes": 31,
                                   "min_leaf": 20, "reg_lambda": 0.0, "max_depth": 12,
                                   "n_estimators": 60},
                           weights="none", calibrate=None, decision="offset",
                           note="new families + HGB retuned independently of the GA"),
    # ---- model tuning ------------------------------------------------------------
    "hgb_early_stop": dict(columns=None, params={"early_stopping": "inner"}, weights="none",
                           calibrate=None, decision="offset",
                           note="HGB early stopping on the last 15 % of each training fold"),
    "hgb_reg": dict(columns=None,
                    params={"learning_rate": 0.03, "n_estimators": 400, "min_leaf": 60,
                            "reg_lambda": 5.0, "max_depth": 8},
                    weights="none", calibrate=None, decision="offset",
                    note="slower learning rate + stronger L2 + shallower trees"),
    "hgb_deep": dict(columns=None,
                     params={"learning_rate": 0.15, "n_estimators": 90, "min_leaf": 20,
                             "reg_lambda": 0.01, "max_depth": 14},
                     weights="none", calibrate=None, decision="offset",
                     note="faster learning rate, deeper trees, almost no L2"),
    "logit": dict(columns="all", params={"model": "logit", "reg_lambda": 1.0}, weights="none",
                  calibrate=None, decision="offset",
                  note="linear baseline on all features (is a complex model needed?)"),
    # ---- parsimony ---------------------------------------------------------------
    "pruned_collinear": dict(columns="collinear_pruned", params={}, weights="none",
                             calibrate=None, decision="offset",
                             note="champion columns after dropping |r| > 0.9 duplicates"),
    "stable_top30": dict(columns="stable_top30", params={}, weights="none",
                         calibrate=None, decision="offset",
                         note="30 most importance-stable champion features"),
}


_DERIVED = ("collinear_pruned", "stable_top30", "importance_pruned")


def _registry() -> dict:
    """Single-model variants + ensembles (ensembles reuse the champion columns)."""
    out = dict(VARIANTS)
    for name, spec in ENSEMBLES.items():
        out[name] = {"weights": "equal", "calibrate": None, "decision": "offset",
                     "columns": None, "params": {}, **spec}
    return out


def names() -> list:
    return list(_registry())


def get(name: str, ds=None, champion_columns=None, derived: dict | None = None) -> dict:
    """Return a concrete variant.  ``derived`` supplies data-driven column lists."""
    reg = _registry()
    if name not in reg:
        raise KeyError(f"unknown variant {name!r}; known: {sorted(reg)}")
    v = {"name": name, **reg[name]}
    if ds is not None:
        spec = v["columns"]
        if v.get("members"):
            v["columns"] = resolve_columns(ds, spec, champion_columns or [])
            return v
        if isinstance(spec, str) and spec in _DERIVED:
            if not derived or spec not in derived:
                raise ValueError(f"variant {name!r} needs derived columns {spec!r}")
            v["columns"] = [c for c in derived[spec] if c in set(ds.names)]
        elif spec != "all":
            v["columns"] = resolve_columns(ds, spec, champion_columns or [])
    return v


def params_for(variant: dict, champion_params: dict) -> dict:
    p = {**core.DEFAULTS, **champion_params, **variant.get("params", {})}
    return p
