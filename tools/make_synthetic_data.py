"""Generate a *synthetic* benchmark-shaped dataset for local development only.

The real ``data/train_benchmark_1.csv`` is distributed with the course materials and is
**not** part of this repository.  Every experiment script here accepts ``--data`` so it
can be pointed at the real file; when the file is absent this generator produces a
stand-in with the same contract:

* columns ``time`` and ``label`` plus an arbitrary number of feature columns,
* rows in ascending time order, no shuffling,
* labels in {-1, 0, 1} defined by a triple barrier (stop-loss hit first / neither /
  take-profit hit first) over a fixed horizon, with the last block of rows unlabelled
  (``NaN``), exactly as the guide describes,
* some missing feature values.

The synthetic price process contains a slow latent drift plus volatility clustering, so
a causal model *can* beat a constant baseline - it is a sanity-check signal, not a
claim about the real data.

    python tools/make_synthetic_data.py --out data/train_benchmark_1.csv --rows 20000
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


def simulate(rows: int = 60000, seed: int = 7, horizon: int = 60, tp: float = 0.022,
             sl: float = 0.022, nan_frac: float = 0.02, tail_unlabeled: int | None = None,
             start: str = "2024-01-02 09:30") -> pd.DataFrame:
    """Simulate a benchmark-shaped frame with ``rows`` *tradable* (session) rows."""
    rng = np.random.default_rng(seed)

    # ---- 1. timestamp grid restricted to trading sessions (irregular gaps) --------
    per_day = 8 * 12                       # 5-minute bars between 09:30 and 17:00
    day = pd.Timestamp(start).normalize()
    stamps = []
    while len(stamps) < rows:
        if day.dayofweek < 5:
            stamps.extend(pd.date_range(day + pd.Timedelta(hours=9, minutes=30), periods=per_day, freq="5min"))
        day += pd.Timedelta(days=1)
    ts = pd.DatetimeIndex(stamps[:rows])
    n = len(ts)

    # ---- 2. price process: slow latent drift + AR(1) log-volatility ---------------
    phase = rng.uniform(0, 2 * np.pi)
    freq = rng.uniform(1 / 900, 1 / 250)
    latent = 0.30 * np.sin(2 * np.pi * freq * np.arange(n) + phase)
    # regime shifts: a few multi-thousand-bar mean-reverting regimes
    regime = np.zeros(n)
    for _ in range(max(2, n // 8000)):
        a = int(rng.integers(0, n))
        regime[a:] += rng.normal(0, 0.25)
    latent = latent + pd.Series(regime).rolling(500, min_periods=1).mean().to_numpy()

    logvol = np.zeros(n)
    for t in range(1, n):
        logvol[t] = 0.985 * logvol[t - 1] + 0.08 * rng.standard_normal()
    vol = 0.0016 * np.exp(logvol)

    eps = rng.standard_normal(n)
    ret = latent * vol + vol * eps
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[close[0]], close[:-1]])
    wick = np.abs(rng.standard_normal(n)) * vol * close
    high = np.maximum(open_, close) + wick
    low = np.minimum(open_, close) - wick
    volume = np.exp(9 + 0.6 * rng.standard_normal(n)) * (1 + 4 * np.abs(ret) / vol.clip(1e-9))

    # ---- 3. triple-barrier labels over the *visible* series ------------------------
    labels = np.full(n, 0.0)
    target_up, target_dn = 1.0 + tp, 1.0 - sl
    last_labeled = n - (tail_unlabeled if tail_unlabeled is not None else horizon + 10)
    for t in range(max(0, last_labeled)):
        entry = close[t]
        stop = min(t + horizon, n - 1)
        lab = 0
        for j in range(t + 1, stop + 1):
            hit_up = high[j] >= entry * target_up
            hit_dn = low[j] <= entry * target_dn
            if hit_dn:
                lab = -1            # both barriers in one bar -> pessimistic assumption
                break
            if hit_up:
                lab = 1
                break
        labels[t] = lab
    labels[max(0, last_labeled):] = np.nan
    ret1 = np.concatenate([[0.0], np.diff(np.log(close))])

    def rolling(a, w, fn):
        return pd.Series(a).rolling(w, min_periods=max(2, w // 3)).apply(fn, raw=True).to_numpy()

    def zscore(a, w):
        s = pd.Series(a)
        m = s.rolling(w, min_periods=5).mean()
        sd = s.rolling(w, min_periods=5).std()
        return ((s - m) / sd.replace(0, np.nan)).to_numpy()

    rng_hilo = (high - low) / close
    df = pd.DataFrame({
        "time": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "ret_1": ret1,
        "ret_3": pd.Series(ret1).rolling(3, min_periods=1).sum().to_numpy(),
        "ret_12": pd.Series(ret1).rolling(12, min_periods=1).sum().to_numpy(),
        "zscore_close": zscore(close, 50),
        "vol_20": pd.Series(ret1).rolling(20, min_periods=3).std().to_numpy(),
        "vol_ratio": (pd.Series(ret1).rolling(10, min_periods=3).std()
                      / pd.Series(ret1).rolling(60, min_periods=5).std()).to_numpy(),
        "rsi_14": (100 - 100 / (1 + pd.Series(np.maximum(ret1, 0)).rolling(14, min_periods=4).mean()
                                / pd.Series(np.maximum(-ret1, 0)).rolling(14, min_periods=4).mean())).to_numpy(),
        "atr_14": rolling(rng_hilo, 14, np.mean),
        "range_pos": ((close - pd.Series(low).rolling(30, min_periods=5).min())
                      / (pd.Series(high).rolling(30, min_periods=5).max()
                         - pd.Series(low).rolling(30, min_periods=5).min())).to_numpy(),
        "volume_z": zscore(np.log(volume), 40),
        "trend_50": (close / pd.Series(close).rolling(50, min_periods=5).mean() - 1).to_numpy(),
        "ma_gap": (pd.Series(close).rolling(10, min_periods=3).mean()
                   / pd.Series(close).rolling(80, min_periods=8).mean() - 1).to_numpy(),
    })

    # inject missing values like the real file
    feat_cols = [c for c in df.columns if c not in ("time", "label")]
    mask = rng.random(df[feat_cols].shape) < nan_frac
    df[feat_cols] = df[feat_cols].mask(mask)
    for c in feat_cols:
        if rng.random() < 0.3:                        # some columns drop out for a stretch
            a = int(rng.integers(0, max(1, len(df) - 400)))
            df.loc[a:a + int(rng.integers(50, 400)), c] = np.nan

    df["label"] = labels.astype(float)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/train_benchmark_1.csv")
    ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    df = simulate(rows=args.rows, seed=args.seed)
    df.to_csv(args.out, index=False)
    dist = df["label"].value_counts(dropna=True).sort_index()
    print(f"wrote {args.out}: {len(df)} rows, {df.columns.size} columns")
    print("label distribution:", {int(k): int(v) for k, v in dist.items()},
          f"| unlabelled: {int(df['label'].isna().sum())}")
    print("missing feature cells: %.2f%%" % (100 * df[[c for c in df.columns if c not in ('time', 'label')]]
                                             .isna().to_numpy().mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
