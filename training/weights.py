"""Lopez de Prado style sample weights for overlapping triple-barrier labels.

Three ingredients, multiplied and normalised to sum to the number of samples:

* **uniqueness** -- each label spans the bars ``[t, t + H]`` (``H`` from
  ``tools/audit.py``).  A bar shared by many labels is information the model sees many times
  over, so ``u_t = mean over bars of its span of 1 / (#labels covering that bar)``.
* **return attribution** -- ``|move over the label window|`` relative to its cross-sectional
  median: big moves are the events we care about, quiet bars carry almost no information.
* **time decay** -- ``0.5 ** (a / half_life)`` where ``a`` is the *distance from the end of
  the training set*, so recent rows dominate and older regimes fade out.

Weights are computed for the **labelled rows only** and are a training-time device: they are
passed as ``sample_weight`` to every estimator (``training/core.py``) and never reach the
artifact, so ``model.py`` stays a pure function of ``window``.

    python tools/weights.py --data data/train_benchmark_1.csv      # inspect the distribution
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["uniqueness", "return_attribution", "time_decay", "sample_weights", "DEFAULT_W", "attribution"]


DEFAULT_W = {"uniqueness": 1.0, "attribution": 1.0, "decay": 1.0}


def _price_proxy(df: pd.DataFrame, columns: list | None = None) -> np.ndarray:
    """A label-agnostic price path: cumulative sum of the column that behaves like a return.

    Preference order: a column whose name looks like a return (``ret*``), else the column
    with the largest absolute autocorrelation-free variance contribution - in practice the
    first is a good proxy for the cumulative log-price used for attribution.
    """
    cols = columns or [c for c in df.columns if c not in ("label", "time")]
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    ret_like = [c for c in num.columns if c.lower().startswith(("ret", "logret", "return"))]
    if ret_like:
        r = num[ret_like[0]].fillna(0.0).to_numpy(dtype=float)
        return np.cumsum(r)
    x = num.fillna(0.0).to_numpy(dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    scale = np.nanstd(x, axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return np.cumsum((x / scale).mean(axis=1))


def uniqueness(n: int, horizon: int, labelled: np.ndarray) -> np.ndarray:
    """Mean uniqueness of each labelled row's label window ``[t, t+horizon]``."""
    cover = np.zeros(n + horizon + 2, dtype=float)
    for t in np.flatnonzero(labelled):
        cover[t: min(t + horizon + 1, n)] += 1.0
    cover = np.maximum(cover, 1.0)
    inv = 1.0 / cover
    csum = np.concatenate([[0.0], np.cumsum(inv)])
    out = np.full(n, np.nan)
    for t in np.flatnonzero(labelled):
        hi = min(t + horizon + 1, n)
        out[t] = (csum[hi] - csum[t]) / (hi - t)
    return out


def return_attribution(prices: np.ndarray, horizon: int, labelled: np.ndarray) -> np.ndarray:
    """``|path(t+horizon) - path(t)|`` divided by its median over labelled rows."""
    n = len(prices)
    out = np.full(n, np.nan)
    hi = np.minimum(np.arange(n) + horizon, n - 1)
    move = np.abs(prices[hi] - prices)
    med = np.nanmedian(move[labelled]) if labelled.any() else 0.0
    med = med if np.isfinite(med) and med > 0 else 1.0
    out[labelled] = move[labelled] / med
    return out


def time_decay(n: int, labelled: np.ndarray, half_life: int) -> np.ndarray:
    """``0.5 ** (age / half_life)`` with ``age`` measured from the last labelled row."""
    out = np.ones(n, dtype=float)
    idx = np.flatnonzero(labelled)
    if idx.size == 0 or half_life <= 0:
        return out
    last = idx[-1]
    age = last - np.arange(n)
    out = 0.5 ** (np.maximum(age, 0) / float(half_life))
    out[~labelled] = np.nan
    return out


def sample_weights(df: pd.DataFrame, labelled: np.ndarray, horizon: int,
                   half_life: int, w: dict | None = None, columns: list | None = None,
                   exponent: float = 1.0) -> np.ndarray:
    """Combined sample weights (NaN on unlabelled rows), normalised to mean 1 over labelled."""
    w = {**DEFAULT_W, **(w or {})}
    n = len(df)
    prices = _price_proxy(df, columns)
    u = uniqueness(n, horizon, labelled)
    a = return_attribution(prices, horizon, labelled)
    d = time_decay(n, labelled, half_life)

    parts = []
    if w["uniqueness"] > 0:
        parts.append(np.where(labelled, u, np.nan) ** w["uniqueness"])
    if w["attribution"] > 0:
        parts.append(np.where(labelled, a, np.nan) ** w["attribution"])
    if w["decay"] > 0:
        parts.append(np.where(labelled, d, np.nan) ** w["decay"])
    if not parts:
        out = np.where(labelled, 1.0, np.nan)
    else:
        out = np.ones(n)
        for p in parts:
            out = out * np.where(np.isfinite(p), p, 1.0)
        out[~labelled] = np.nan
    if exponent != 1.0:
        out = np.where(labelled, out ** exponent, np.nan)
    finite = out[np.isfinite(out)]
    if finite.size and finite.mean() > 0:
        out = out / finite.mean()
    return out


def attribution(df: pd.DataFrame, labelled: np.ndarray, horizon: int = 78,
                half_life: int | None = None) -> dict:
    """Diagnostics: correlation of each label with the future path, as a sanity check."""
    n = len(df)
    prices = _price_proxy(df)
    hi = np.minimum(np.arange(n) + horizon, n - 1)
    future = (prices[hi] - prices)
    y = df["label"].to_numpy(dtype=float)
    m = labelled & np.isfinite(y) & np.isfinite(future)
    corr = {
        "corr_label_future_move": float(np.corrcoef(y[m], future[m])[0, 1]) if m.sum() > 2 else float("nan"),
        "corr_label_sign_future": float(np.corrcoef(np.sign(y[m] + 1e-12), future[m])[0, 1])
        if m.sum() > 2 else float("nan"),
    }
    half_life = half_life or max(1000, n // 4)
    w = sample_weights(df, labelled, horizon, half_life)
    return {"corr": corr, "weight_summary": _summary(w[np.isfinite(w)]), "half_life": half_life}


def _summary(w: np.ndarray) -> dict:
    if w.size == 0:
        return {}
    q = np.percentile(w, [1, 5, 25, 50, 75, 95, 99])
    return {"n": int(w.size), "mean": float(w.mean()), "min": float(w.min()), "max": float(w.max()),
            "p1": float(q[0]), "p5": float(q[1]), "p25": float(q[2]), "p50": float(q[3]),
            "p75": float(q[4]), "p95": float(q[5]), "p99": float(q[6])}


def weights_for_positions(df: pd.DataFrame, pos: np.ndarray, horizon: int = 78,
                          half_life: int | None = None, w: dict | None = None,
                          exponent: float = 1.0) -> np.ndarray:
    """Combined weights for a *fold's* training rows only (decay relative to the fold).

    ``pos`` must be sorted row positions inside the fold's training set.  Uniqueness and
    attribution are properties of the row, but time decay is measured from the last
    training row of *this* fold, so a fold never looks at the evaluation block's position.
    """
    pos = np.asarray(pos, dtype=int)
    if pos.size == 0:
        return np.zeros(0)
    w = {**DEFAULT_W, **(w or {})}
    n = len(df)
    labelled = np.zeros(n, dtype=bool)
    labelled[pos] = True
    prices = _price_proxy(df)

    out = np.ones(pos.size)
    if w["uniqueness"] > 0:
        u = np.where(labelled, uniqueness(n, horizon, labelled), np.nan)
        uu = u[pos]
        out *= np.where(np.isfinite(uu), uu, 1.0) ** w["uniqueness"]
    if w["attribution"] > 0:
        a = np.where(labelled, return_attribution(prices, horizon, labelled), np.nan)
        aa = a[pos]
        out *= np.where(np.isfinite(aa), aa, 1.0) ** w["attribution"]
    if w["decay"] > 0:
        hl = half_life or max(1000, n // 4)
        age = pos[-1] - pos
        out *= (0.5 ** (np.maximum(age, 0) / float(hl))) ** w["decay"]
    if exponent != 1.0:
        out = out ** exponent
    if not np.isfinite(out).all():
        out = np.where(np.isfinite(out), out, 1.0)
    mean = out.mean()
    if mean > 0:
        out = out / mean
    return np.clip(out, 0.05, 20.0)
