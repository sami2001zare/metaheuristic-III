"""Contract check for a *new* dataset before any experiment is run on it.

The whole project so far was validated on a synthetic stand-in with the same contract as the
course data.  The single binding constraint is therefore: when the real CSV arrives, the
pipeline must be able to tell immediately whether it is compatible, and refuse to run (rather
than silently produce numbers) if it is not.

Checks, in order of how badly they bite:

1. **columns** — ``time`` and ``label`` present; at least two numeric inputs; no duplicate names.
2. **time** — parseable, strictly increasing, and the median spacing (the "bar") is reported so
   every lag/z-score window can be re-read in bars rather than rows.
3. **label** — values inside ``{-1, 0, 1}``; trailing unlabelled rows are expected (the last
   rows of the file are the evaluation tail); the class mix is reported because a mix far from
   the training file invalidates every threshold.
4. **gaps** — missing calendar time inside the file (weekends, outages).  Feature code issues
   ``shift`` operations, which do not know about gaps; this is reported as an explicit count.
5. **missing values** — per-column share, and whether the pattern is concentrated in specific
   rows/columns (a structural miss) or scattered.
6. **duplicates** — fully duplicated rows are a hard error (they double-count).
7. **nan labels** — the tail, exactly the situation the model excludes.

Exit code 0 = usable, 1 = at least one **blocking** problem.  Warnings never block.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

__all__ = ["check_frame", "main"]

REQUIRED = ("time", "label")


def _blocking(problems: list, msg: str) -> None:
    problems.append({"level": "error", "message": msg})


def _warn(problems: list, msg: str) -> None:
    problems.append({"level": "warning", "message": msg})


def check_frame(df: pd.DataFrame, expected_features: list | None = None) -> dict:
    """Validate one dataset frame; returns a JSON-serialisable report."""
    problems, info = [], {}
    cols = list(df.columns)
    info["n_rows"] = int(len(df))
    info["n_columns"] = len(cols)

    for c in REQUIRED:
        if c not in cols:
            _blocking(problems, f"missing required column {c!r}")
    if len(set(cols)) != len(cols):
        dup = sorted({c for c in cols if cols.count(c) > 1})
        _blocking(problems, f"duplicate column names: {dup}")

    feature_cols = [c for c in cols if c not in REQUIRED]
    info["n_features"] = len(feature_cols)
    if len(feature_cols) < 2:
        _blocking(problems, "fewer than two numeric input columns")
    non_numeric = [c for c in feature_cols
                   if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        _blocking(problems, f"non-numeric input columns: {non_numeric[:8]}")

    # ---- time -------------------------------------------------------------------
    if "time" in cols:
        try:
            ts = pd.to_datetime(df["time"])
        except Exception as exc:                                   # noqa: BLE001
            _blocking(problems, f"'time' does not parse: {exc}")
            ts = None
        if ts is not None:
            if ts.isna().any():
                _blocking(problems, f"{int(ts.isna().sum())} unparseable timestamps")
            d = np.diff(ts.values.astype("datetime64[s]").astype(np.int64))
            if len(d):
                if (d <= 0).any():
                    _blocking(problems, f"{int((d <= 0).sum())} non-increasing timestamps")
                step = float(np.median(d[d > 0])) if (d > 0).any() else float("nan")
                info["bar_seconds"] = step
                info["span"] = str(ts.iloc[-1] - ts.iloc[0]) if len(ts) > 1 else "0"
                gaps = d[d > 1.5 * step] if step > 0 else np.array([])
                info["n_gaps"] = int(len(gaps))
                info["largest_gap_seconds"] = float(gaps.max()) if len(gaps) else 0.0
                if len(gaps):
                    _warn(problems, f"{len(gaps)} calendar gaps larger than 1.5 bars "
                                    f"(largest {info['largest_gap_seconds'] / 3600:.1f} h); "
                                    "row-based lags/z-scores do not reset across them")
            info["n_duplicate_rows"] = int(df.duplicated(subset=feature_cols).sum())
            if info["n_duplicate_rows"]:
                _blocking(problems, f"{info['n_duplicate_rows']} duplicate rows in the inputs")

    # ---- label ------------------------------------------------------------------
    if "label" in cols:
        lab = pd.to_numeric(df["label"], errors="coerce")
        uniq = sorted(set(lab.dropna().astype(int)))
        info["labels"] = uniq
        bad = [v for v in uniq if v not in (-1, 0, 1)]
        if bad:
            _blocking(problems, f"labels outside {{-1,0,1}}: {bad}")
        nan_tail = int(lab.isna().sum())
        info["n_nan_labels"] = nan_tail
        if nan_tail:
            tail_nan = bool(lab.tail(nan_tail).isna().all())
            info["nan_labels_at_tail"] = tail_nan
            if not tail_nan:
                _warn(problems, "unlabelled rows are not a contiguous tail block")
        counts = lab.dropna().astype(int).value_counts().to_dict()
        info["class_counts"] = {str(k): int(v) for k, v in sorted(counts.items())}
        if len(counts) < 3:
            _warn(problems, f"only {len(counts)} classes present in this file")
        share = {k: v / max(1, sum(counts.values())) for k, v in counts.items()}
        if share and max(share.values()) > 0.75:
            _warn(problems, "one class exceeds 75 % of labelled rows; thresholds tuned on "
                            "another mix will not transfer")

    # ---- missing values ---------------------------------------------------------
    miss = df[feature_cols].isna().mean() if feature_cols else pd.Series(dtype=float)
    info["missing_share"] = float(miss.mean()) if len(miss) else 0.0
    worst = miss.sort_values(ascending=False).head(5) if len(miss) else miss
    info["worst_missing"] = {str(k): float(v) for k, v in worst.items()}
    all_nan = [c for c, v in miss.items() if v >= 0.999]
    if all_nan:
        _blocking(problems, f"columns that are entirely empty: {all_nan[:8]}")
    if info["missing_share"] > 0.5:
        _warn(problems, "more than half of all input cells are missing")

    # ---- compatibility with the trained package ---------------------------------
    if expected_features:
        missing = [c for c in expected_features if c not in cols]
        extra = [c for c in feature_cols if c not in set(expected_features)]
        info["missing_expected_features"] = missing
        info["extra_features"] = extra[:20]
        if missing:
            _blocking(problems, f"{len(missing)} input columns used by the shipped model are "
                                f"absent, e.g. {missing[:6]}")

    return {"ok": not any(p["level"] == "error" for p in problems),
            "problems": problems, "info": info}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/train_benchmark_1.csv")
    ap.add_argument("--expected-features", default=None,
                    help="JSON artifact with a 'feature_columns' list (default: package cfg)")
    ap.add_argument("--out", default="reports/schema_check.json")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.data)
    expected = None
    if args.expected_features:
        with open(args.expected_features, "r", encoding="utf-8") as fh:
            expected = json.load(fh).get("feature_columns") or json.load(fh).get("selected")
    rep = check_frame(df, expected)
    rep["file"] = args.data
    for p in rep["problems"]:
        print(f"[{p['level']:7s}] {p['message']}")
    i = rep["info"]
    print(f"\nrows {i['n_rows']}, inputs {i['n_features']}, bar {i.get('bar_seconds')} s, "
          f"labels {i.get('labels')}, missing {i['missing_share']:.2%}")
    if i.get("class_counts"):
        print("class mix:", i["class_counts"])
    print("VERDICT:", "usable" if rep["ok"] else "NOT usable")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2)
        print(f"wrote {args.out}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
