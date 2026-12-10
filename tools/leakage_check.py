"""Run the leakage self-check on the training file.

    python tools/leakage_check.py --data data/train_benchmark_1.csv

Reports the strongest single-feature associations with the label, the chance level from
shuffled labels, the label's relationship with the *future* path (audit only, never a
feature), and flags a purged model whose score looks too good to be true.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.data import REPO, build_dataset, forward_return, leakage_check  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--out", default=os.path.join(REPO, "reports", "leakage_check.json"))
    args = ap.parse_args(argv)

    ds = build_dataset(args.data)
    chk = leakage_check(ds)
    lab = ds.df["label"].to_numpy(dtype=float)
    m = np.isfinite(lab)

    fwd = {}
    for k in (12, 30, 78, 120):
        f = forward_return(ds.df, k)
        ok = m & np.isfinite(f)
        fwd[k] = {"corr_with_label": float(np.corrcoef(f[ok], lab[ok])[0, 1])}

    res = {**chk, "forward_return_corr": fwd,
           "data": {"path": os.path.abspath(args.data), "rows": int(len(ds))}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)

    print("== strongest single past-only features ==")
    for auc, nm in chk["top_features"]:
        print(f"  {nm:<26} OVR AUC {auc:.3f}")
    print(f"  chance level (shuffled labels)  {chk['chance_level']:.3f}")
    print(f"  mechanical leakage suspected:   {chk['mechanical_leakage_suspected']}")
    print("\n== label vs FUTURE path (audit only; never a feature) ==")
    for k, v in fwd.items():
        print(f"  future {k:>3}-bar return vs label: r = {v['corr_with_label']:+.3f}")
    print("\n" + chk["note"])
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
