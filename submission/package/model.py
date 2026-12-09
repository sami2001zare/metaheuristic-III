"""Model Package entry point for benchmark_1 (three-class classification: -1 / 0 / 1).

Contract implemented here (see docs/ for details):

    class Model:
        def __init__(self, artifacts_dir): ...   # load weights + fitted preprocessing
        def reset(self, seed): ...               # clear inference state, seed RNG
        def update(self, window, now) -> int: ...# exactly one of -1, 0, 1

Design notes
------------
* **No lookahead.**  Every feature is a function of the last ``MAX_LOOKBACK`` rows of
  ``window`` (the window only ever contains rows up to and including ``now``).  With
  ``MAX_LOOKBACK = 250 < 288`` the feature vector is fully defined from the first
  scored row of an evaluation block onwards, so training and inference compute
  *exactly* the same numbers (:func:`compute_last_row` is the only implementation,
  used both offline and online).
* **Fitted preprocessing only.**  Column standardisation statistics, the NaN fill
  values and the selected feature list are all fitted on training data only and
  stored in ``artifacts/features.json``.
* **Determinism.**  Inference is a deterministic function of ``window``; the RNG is
  seeded in ``reset`` and never used at prediction time.
* **Dependencies.**  numpy / pandas / scikit-learn / joblib only (all pre-installed
  in the grading environment), so the package needs no downloads.
"""

from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

LABELS = (-1, 0, 1)
TIME_COL = "time"
LABEL_COL = "label"

# Windows (in bars) used by the feature library.  The largest one defines
# MAX_LOOKBACK; it must stay well below the 288-row warm-up so that every feature
# is fully defined at the first scored row.
WINDOWS = (5, 20, 50, 60, 100, 250)
MAX_LOOKBACK = max(WINDOWS)


# --------------------------------------------------------------------------------------
# feature library (single implementation, used offline and online)
# --------------------------------------------------------------------------------------
def _nan_stat(func, block: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(block, axis=0)


def compute_last_row(A: np.ndarray, tmin: np.ndarray, tsec: np.ndarray, cfg: dict) -> dict:
    """Compute one feature dict for the *last* row of ``A``.

    Parameters
    ----------
    A : (m, C) float array of the last ``m <= MAX_LOOKBACK`` rows of the raw feature
        columns (``m`` may be smaller at the very start of a block; unavailable
        statistics then come back as NaN and are filled with the fitted values).
    tmin : (m,) minutes-since-midnight of each row (NaN when unparseable).
    tsec : (m,) seconds between consecutive rows (NaN on the first row).
    """
    eps = 1e-12
    m, C = A.shape
    feats = {}

    # --- per-window statistics, computed once and reused by several families ------
    stats = {}
    for w in WINDOWS:
        if m >= w:
            blk = A[m - w:]
            mean = _nan_stat(np.nanmean, blk)
            std = _nan_stat(np.nanstd, blk)
            mn = _nan_stat(np.nanmin, blk)
            mx = _nan_stat(np.nanmax, blk)
        else:
            nan = np.full(C, np.nan)
            mean = std = mn = mx = nan
        stats[w] = (mean, std, mn, mx)

    cur = A[-1]
    d1 = cur - A[-2] if m >= 2 else np.full(C, np.nan)
    # column-standardised current value (fitted stats) -> cross-sectional features
    cmean = np.asarray(cfg["col_mean"], dtype=float)
    cstd = np.asarray(cfg["col_std"], dtype=float)
    z_cur = (cur - cmean) / np.where(cstd > eps, cstd, 1.0)

    for j, col in enumerate(cfg["feature_columns"]):
        feats[f"{col}__raw"] = cur[j]
        feats[f"{col}__d1"] = d1[j]
        for k in (1, 2, 3):
            feats[f"{col}__lag{k}"] = A[m - 1 - k, j] if m >= k + 1 else np.nan
        for w in (20, 100, 250):
            mean, std, mn, mx = stats[w]
            feats[f"{col}__z{w}"] = (cur[j] - mean[j]) / max(std[j], eps) if np.isfinite(std[j]) else np.nan
        mean, std, mn, mx = stats[50]
        rng = mx[j] - mn[j]
        feats[f"{col}__pos50"] = (cur[j] - mn[j]) / rng if np.isfinite(rng) and rng > eps else np.nan
        for w in (5, 20, 60):
            feats[f"{col}__mom{w}"] = cur[j] - A[m - 1 - w, j] if m >= w + 1 else np.nan
        s20 = stats[20][1][j]
        s100 = stats[100][1][j]
        feats[f"{col}__vr"] = s20 / s100 if np.isfinite(s20) and np.isfinite(s100) and s100 > eps else np.nan

    # --- cross-sectional (market state) features ---------------------------------
    zm = _nan_stat(np.nanmean, z_cur) if C else np.nan
    feats["xsec__mean"] = zm
    feats["xsec__disp"] = _nan_stat(np.nanstd, z_cur) if C else np.nan
    if m >= 2:
        feats["xsec__dmean"] = _nan_stat(np.nanmean, d1)
    else:
        feats["xsec__dmean"] = np.nan
    s20m = _nan_stat(np.nanmean, stats[20][1])
    s100m = _nan_stat(np.nanmean, stats[100][1])
    feats["xsec__vr"] = s20m / s100m if np.isfinite(s20m) and np.isfinite(s100m) and s100m > eps else np.nan
    feats["xsec__absmean"] = _nan_stat(np.nanmean, np.abs(z_cur)) if C else np.nan

    # --- calendar / session features ---------------------------------------------
    tod = tmin[-1]
    feats["time__tod_sin"] = np.sin(2 * np.pi * tod / 1440.0) if np.isfinite(tod) else np.nan
    feats["time__tod_cos"] = np.cos(2 * np.pi * tod / 1440.0) if np.isfinite(tod) else np.nan
    dow = None
    if np.isfinite(tod):
        # day-of-week is derived from the parsed timestamp by the caller via cfg["_dow"]
        dow = cfg.get("_dow_last", np.nan)
    feats["time__dow_sin"] = np.sin(2 * np.pi * (dow or 0) / 7.0) if np.isfinite(dow) else np.nan
    feats["time__dow_cos"] = np.cos(2 * np.pi * (dow or 0) / 7.0) if np.isfinite(dow) else np.nan
    feats["time__dt_log"] = np.log1p(tsec[-1]) if np.isfinite(tsec[-1]) else np.nan
    # session opening effect: bar is right after an unusually long gap
    if m >= 2 and np.isfinite(tsec[-1]) and np.isfinite(np.nanmedian(tsec)):
        feats["time__gap"] = float(tsec[-1] > 2.0 * np.nanmedian(tsec))
    else:
        feats["time__gap"] = np.nan
    return feats


def build_features(df: pd.DataFrame, cfg: dict, last_only: bool = False) -> np.ndarray:
    """Feature matrix for ``df`` (or just the last row when ``last_only``).

    Rows of ``df`` must be in time order.  Only backward-looking windows are used;
    the returned matrix has one row per input row, aligned by position.
    """
    n = len(df)
    A = np.full((n, len(cfg["feature_columns"])), np.nan)
    for j, c in enumerate(cfg["feature_columns"]):
        if c in df.columns:
            A[:, j] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

    # timestamp-derived arrays (calendar features are optional: NaN when unparseable)
    tmin = np.full(n, np.nan)
    tdow = np.full(n, np.nan)
    tsec = np.full(n, np.nan)
    if TIME_COL in df.columns:
        try:
            if pd.api.types.is_numeric_dtype(df[TIME_COL]):
                ts = pd.to_datetime(df[TIME_COL], unit="s", errors="coerce", utc=True)
            else:
                # ISO-8601 fast path (no per-element dateutil parsing, no warning);
                # fall back to inference only for unusual timestamp spellings.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        ts = pd.to_datetime(df[TIME_COL], format="ISO8601", errors="coerce", utc=True)
                    except (ValueError, TypeError):
                        ts = pd.Series(pd.NaT, index=df.index)
                    if ts.isna().all():
                        ts = pd.to_datetime(df[TIME_COL].astype(str), errors="coerce", utc=True)
            if not ts.isna().all():
                tmin = ts.dt.hour.to_numpy(dtype=float) * 60.0 + ts.dt.minute.to_numpy(dtype=float)
                tdow = ts.dt.dayofweek.to_numpy(dtype=float)
                tsec[1:] = np.diff(ts.astype("int64").to_numpy(dtype=float)) / 1e9
            else:
                tsec[1:] = 1.0
        except Exception:  # noqa: BLE001
            tsec[1:] = 1.0
    elif n > 1:
        tsec[1:] = 1.0

    names = feature_names(cfg)
    name_idx = {nm: i for i, nm in enumerate(names)}
    rows = [n - 1] if last_only else list(range(n))
    out = np.full((len(rows), len(names)), np.nan)
    local = dict(cfg)
    for r_out, i in enumerate(rows):
        lo = max(0, i + 1 - MAX_LOOKBACK)
        local["_dow_last"] = tdow[i]
        feats = compute_last_row(A[lo:i + 1], tmin[lo:i + 1], tsec[lo:i + 1], local)
        for nm, v in feats.items():
            j = name_idx.get(nm)
            if j is not None:
                out[r_out, j] = v
    return out


def feature_names(cfg: dict) -> list:
    names = []
    for col in cfg["feature_columns"]:
        names += [f"{col}__raw", f"{col}__d1"]
        names += [f"{col}__lag{k}" for k in (1, 2, 3)]
        names += [f"{col}__z{w}" for w in (20, 100, 250)]
        names += [f"{col}__pos50"]
        names += [f"{col}__mom{w}" for w in (5, 20, 60)]
        names += [f"{col}__vr"]
    names += [
        "xsec__mean",
        "xsec__disp",
        "xsec__dmean",
        "xsec__vr",
        "xsec__absmean",
        "time__tod_sin",
        "time__tod_cos",
        "time__dow_sin",
        "time__dow_cos",
        "time__dt_log",
        "time__gap",
    ]
    return names


def transform(df: pd.DataFrame, cfg: dict, last_only: bool = False) -> np.ndarray:
    """Feature matrix restricted to the selected columns, NaN-in-filled (float32)."""
    raw = build_features(df, cfg, last_only=last_only)
    names = feature_names(cfg)
    idx = [names.index(n) for n in cfg["selected"]]
    X = raw[:, idx]
    fill = np.asarray(cfg["fill"], dtype=float)
    X = np.where(np.isfinite(X), X, fill)
    X = np.clip(X, -1e6, 1e6)
    return X.astype(np.float32)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class Model:
    """Loaded once from ``artifacts_dir``; ``update`` is called once per row in time order."""

    def __init__(self, artifacts_dir):
        self.artifacts_dir = artifacts_dir
        with open(os.path.join(artifacts_dir, "features.json"), "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.cfg = cfg
        self.offsets = np.asarray(cfg.get("offsets", [0.0, 0.0, 0.0]), dtype=float)
        self.classes = np.asarray(cfg.get("classes", list(LABELS)), dtype=int)

        import joblib  # imported lazily so that a missing artifact fails loudly

        self.estimator = joblib.load(os.path.join(artifacts_dir, cfg.get("model_file", "model.joblib")))
        for attr in ("n_jobs", "nthread", "num_threads"):
            if hasattr(self.estimator, attr):
                try:
                    setattr(self.estimator, attr, 1)
                except Exception:  # noqa: BLE001
                    pass
        self.reset(0)

    # grading API ------------------------------------------------------------------
    def reset(self, seed):
        """Clear inference state and seed every RNG (predictions stay deterministic)."""
        self.seed = int(seed)
        np.random.seed(self.seed)
        import random as _random

        _random.seed(self.seed)
        self._last_index = None
        self._history = None

    def update(self, window, now) -> int:
        """Return exactly one integer in {-1, 0, 1} for the row ending at ``now``."""
        if window is None or len(window) == 0:
            return 0
        if len(window) > MAX_LOOKBACK:
            window = window.iloc[-MAX_LOOKBACK:]
        try:
            x = transform(window, self.cfg, last_only=True)
            proba = self.estimator.predict_proba(x)[0]
        except Exception:  # noqa: BLE001 - never raise: a crash rejects the whole submission
            return 0
        proba = np.asarray(proba, dtype=float)
        full = np.full(3, 1e-9)
        for k, c in enumerate(self.estimator.classes_):
            full[int(np.searchsorted(np.asarray(LABELS), int(c)))] = max(proba[k], 1e-9)
        logits = np.log(full) + self.offsets
        return int(self.classes[int(np.argmax(logits))])
