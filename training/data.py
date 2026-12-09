"""Data loading and the (expensive) feature-matrix cache.

The feature matrix is computed **once** with the exact function the package uses at
inference time (``package_template/model.py::build_features``), then cached to
``.cache/`` as a float32 ``.npy`` file.  Every fold, hyper-parameter trial and GA
individual re-uses it - which is what makes a few hundred evolutionary evaluations
affordable on 2 CPU cores.

Nothing here touches the label column when building features (see
``train_columns``): a structural guarantee against label leakage.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_MODEL_PATH = os.path.join(REPO, "package_template", "model.py")
CACHE_DIR = os.path.join(REPO, ".cache")

TIME_COL, LABEL_COL = "time", "label"


def load_package_module():
    """Import the shipped ``model.py`` so training uses the identical feature code."""
    spec = importlib.util.spec_from_file_location("pkg_model_template", PACKAGE_MODEL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def train_columns(df: pd.DataFrame) -> list:
    """Feature columns of the training file (never the label or the timestamp)."""
    return [c for c in df.columns if c not in (LABEL_COL, TIME_COL)]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if LABEL_COL not in df.columns:
        raise SystemExit(f"{path}: no {LABEL_COL!r} column")
    if TIME_COL in df.columns:
        df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True) if not df[TIME_COL].is_monotonic_increasing else df.reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    return df


@dataclass
class Dataset:
    df: pd.DataFrame
    X: np.ndarray          # (n, n_features) float32, NaN already filled with train medians
    y: np.ndarray          # (n,) int, filled with a sentinel where unlabelled
    labelled: np.ndarray   # (n,) bool
    names: list            # feature names, aligned with X columns
    groups: dict           # family -> column indices in X

    def __len__(self):
        return len(self.df)


def feature_groups(names: list) -> dict:
    """Map search-space families to feature-column indices.

    ``col:<input>`` groups let the GA switch a whole input column off; ``fam:<family>``
    groups let it switch a whole feature family off across all inputs.
    """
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
    return groups


def build_dataset(data_path: str, columns: list | None = None, rebuild: bool = False,
                  verbose: bool = True) -> Dataset:
    pkg = load_package_module()
    df = load_data(data_path)
    cols = columns or train_columns(df)
    y_raw = df[LABEL_COL].to_numpy(dtype=float) if LABEL_COL in df.columns else np.full(len(df), np.nan)
    labelled = np.isfinite(y_raw)
    y = np.where(labelled, y_raw, 0).astype(int)

    key = hashlib.sha1(
        json.dumps([os.path.abspath(data_path), os.path.getmtime(data_path), cols]).encode()
    ).hexdigest()[:12]
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"features_{key}.npz")

    if os.path.exists(cache) and not rebuild:
        z = np.load(cache, allow_pickle=True)
        X, names = z["X"], list(z["names"])
        if verbose:
            print(f"[data] loaded cached features {X.shape} from {os.path.basename(cache)}")
    else:
        cfg = {"feature_columns": cols, "col_mean": [0.0] * len(cols), "col_std": [1.0] * len(cols)}
        if verbose:
            print(f"[data] building causal features for {len(df)} rows x {len(cols)} inputs ...")
        Xraw = pkg.build_features(df, cfg)
        names = pkg.feature_names(cfg)
        # fill values are fitted later per fold; keep NaN in the cache
        X = Xraw.astype(np.float32)
        np.savez_compressed(cache, X=X, names=np.array(names, dtype=object))
        if verbose:
            print(f"[data] cached -> {os.path.basename(cache)}  ({X.shape[1]} features)")

    return Dataset(df=df, X=X, y=y, labelled=labelled, names=names, groups=feature_groups(names))
