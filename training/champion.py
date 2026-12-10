"""Resolve the current champion configuration, independently of search-artifact format.

The GA's boolean mask is positional, so it becomes meaningless as soon as the feature
library grows (a new family inserts bits).  This module treats the *selected feature names*
as the durable artifact:

* if ``reports/champion_columns.json`` exists it is authoritative;
* otherwise the newest of ``reports/selection.json`` / ``reports/ea_run.json`` is read and
  its mask is converted to column names with the feature space it was produced with
  (``feature_columns`` recorded in the search artifact, or the pre-review family rules);
* otherwise the all-features default is returned.

    python training/champion.py --data data/train_benchmark_1.csv    # show / persist
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import core                              # noqa: E402
from training.data import REPO, build_dataset, family_of, input_of  # noqa: E402

REPORTS = os.path.join(REPO, "reports")
CHAMPION_PATH = os.path.join(REPORTS, "champion_columns.json")

#: family rules that were in force when ``reports/ea_run.json`` was produced
LEGACY_RULES = {"starts": ("xsec", "time"), "suffix": "leading_letters"}


def legacy_switches(names: list) -> list:
    """Bit order of the original (pre-review) feature library."""
    groups: dict = {}
    for i, nm in enumerate(names):
        if nm.startswith("xsec__"):
            base, fam = "xsec", "xsec"
        elif nm.startswith("time__"):
            base, fam = "time", "time"
        else:
            base, _, rest = nm.partition("__")
            fam = rest.rstrip("0123456789") or "raw"
            groups.setdefault(f"col:{base}", []).append(i)
        groups.setdefault(f"fam:{fam}", []).append(i)
    return sorted(g for g in groups if g.startswith("fam:")) + sorted(g for g in groups if g.startswith("col:"))


def legacy_columns(names: list, mask: list) -> list:
    groups: dict = {}
    for i, nm in enumerate(names):
        if nm.startswith("xsec__"):
            base, fam = "xsec", "xsec"
        elif nm.startswith("time__"):
            base, fam = "time", "time"
        else:
            base, _, rest = nm.partition("__")
            fam = rest.rstrip("0123456789") or "raw"
            groups.setdefault(f"col:{base}", []).append(i)
        groups.setdefault(f"fam:{fam}", []).append(i)
    switches = sorted(g for g in groups if g.startswith("fam:")) + sorted(g for g in groups if g.startswith("col:"))
    idx = set()
    for bit, sw in zip(mask, switches):
        if bit:
            idx.update(groups[sw])
    return [names[i] for i in sorted(idx)]


def load_champion(data_path: str | None = None, rebuild: bool = False) -> dict:
    """Return ``{params, columns, source}`` for the champion."""
    if os.path.exists(CHAMPION_PATH):
        with open(CHAMPION_PATH, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return {"params": {**core.DEFAULTS, **d["params"]}, "columns": d["columns"],
                "source": d.get("source", os.path.basename(CHAMPION_PATH))}

    for name, key in (("selection.json", "winner"), ("ea_run.json", "ea")):
        path = os.path.join(REPORTS, name)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        cand = d.get(key) if key == "winner" else d["ea"]["champion"]
        params = {**core.DEFAULTS, **cand["params"]}
        mask = cand.get("mask")
        if mask is None:
            return {"params": params, "columns": None, "source": f"{name} (all features)"}
        # the old search ran before the feature library grew: convert with the legacy rules
        base = build_dataset(data_path, rebuild=False, verbose=False) if data_path else None
        if base is None:
            return {"params": params, "columns": None, "source": f"{name} (mask unusable offline)"}
        legacy_names = _legacy_feature_names(base)
        cols = legacy_columns(legacy_names, mask)
        # keep only names that still exist in the current library
        cols = [c for c in cols if c in set(base.names)]
        return {"params": params, "columns": cols, "source": f"{name} (mask converted by name)"}
    return {"params": dict(core.DEFAULTS), "columns": None, "source": "defaults"}


def _legacy_feature_names(ds) -> list:
    """Feature names of the original library, in the original order.

    The current parser keeps every original name unchanged and appends new families, so the
    original list is the current list minus the new families.
    """
    new_fams = {"voln", "vol", "regime", "vratio"}
    return [nm for nm in ds.names if family_of(nm) not in new_fams]


def save_champion(params: dict, columns: list, source: str) -> None:
    os.makedirs(REPORTS, exist_ok=True)
    with open(CHAMPION_PATH, "w", encoding="utf-8") as fh:
        json.dump({"params": params, "columns": columns, "source": source,
                   "saved": __import__("time").strftime("%Y-%m-%dT%H:%M:%S")}, fh, indent=2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "data", "train_benchmark_1.csv"))
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args(argv)
    champ = load_champion(args.data)
    cols = champ["columns"]
    print(f"source: {champ['source']}")
    print(f"model : {champ['params']['model']}")
    print(f"columns: {len(cols) if cols else 'all'}")
    if cols:
        from collections import Counter
        print("by family:", dict(Counter(family_of(c) for c in cols)))
        print("by input :", dict(Counter(input_of(c) for c in cols)))
    if args.save and cols:
        save_champion(champ["params"], cols, champ["source"])
        print(f"saved -> {CHAMPION_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
