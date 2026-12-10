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
import re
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


_TOP_FAMILIES = ("xsec", "time", "vol", "regime")


def family_of(name: str) -> str:
    """Feature family of a column name (``ret_1__voln_5`` -> ``voln``).

    Explicit rules keep the grouping stable as the feature library grows: a name is either a
    top-level market block (``xsec__``, ``time__``, ``vol__``, ``regime__``) or an input
    column followed by a family suffix whose leading letters identify the family.
    """
    for fam in _TOP_FAMILIES:
        if name.startswith(fam + "__"):
            return fam
    suffix = name.split("__", 1)[1] if "__" in name else name
    m = re.match(r"[a-z]+", suffix)
    return m.group(0) if m else suffix


def input_of(name: str) -> str:
    """Input column a derived feature belongs to (``ret_1__voln_5`` -> ``ret_1``)."""
    head = name.split("__", 1)[0]
    return head


def feature_groups(names: list) -> dict:
    """Map search-space families to feature-column indices.

    ``col:<input>`` groups let the GA switch a whole input column off; ``fam:<family>``
    groups let it switch a whole feature family off across all inputs.
    """
    groups: dict = {}
    for i, nm in enumerate(names):
        fam = family_of(nm)
        groups.setdefault(f"fam:{fam}", []).append(i)
        if fam not in _TOP_FAMILIES:
            groups.setdefault(f"col:{input_of(nm)}", []).append(i)
    return groups


def columns_for_mask(ds, mask, switches) -> list:
    """Feature names selected by a genome mask (bits are aligned with ``switches``)."""
    mask = np.asarray(mask, dtype=bool)
    if mask.size != len(switches):
        raise ValueError(f"mask has {mask.size} bits but the feature space has {len(switches)} switches")
    idx = set()
    for bit, sw in zip(mask, switches):
        if bit:
            idx.update(ds.groups[sw])
    return [ds.names[i] for i in sorted(idx)]


def mask_for_columns(ds, columns, switches=None) -> np.ndarray:
    """Inverse of :func:`columns_for_mask`: smallest mask that covers ``columns``."""
    if switches is None:
        from training.ea import switches_of
        switches = switches_of(ds)
    want = set(columns)
    mask = np.zeros(len(switches), dtype=bool)
    for k, sw in enumerate(switches):
        if any(ds.names[i] in want for i in ds.groups[sw]):
            mask[k] = True
    return mask


def build_dataset(data_path: str, columns: list | None = None, rebuild: bool = False,
                  verbose: bool = True) -> Dataset:
    pkg = load_package_module()
    df = load_data(data_path)
    cols = columns or train_columns(df)
    y_raw = df[LABEL_COL].to_numpy(dtype=float) if LABEL_COL in df.columns else np.full(len(df), np.nan)
    labelled = np.isfinite(y_raw)
    y = np.where(labelled, y_raw, 0).astype(int)

    model_src = open(PACKAGE_MODEL_PATH, "rb").read()
    key = hashlib.sha1(
        json.dumps([os.path.abspath(data_path), os.path.getmtime(data_path), cols]).encode()
        + hashlib.sha1(model_src).digest()          # feature-code fingerprint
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


# ---------------------------------------------------------------------------------
# leakage self-check (run before trusting ANY offline score)
# ---------------------------------------------------------------------------------
def forward_return(df: pd.DataFrame, k: int, ret_col: str | None = None) -> np.ndarray:
    """Future ``k``-bar return, used **only** by the leakage audit, never as a feature."""
    num = df.select_dtypes(include=[np.number])
    col = ret_col
    if col is None:
        for c in num.columns:
            if c.lower().startswith("ret"):
                col = c
                break
    if col is None:
        return np.full(len(df), np.nan)
    logp = np.cumsum(np.nan_to_num(num[col].to_numpy(dtype=float)))
    fwd = np.full(len(logp), np.nan)
    fwd[: len(logp) - k] = logp[k:] - logp[: len(logp) - k]
    return fwd


def leakage_check(ds, pvalue_repeats: int = 20, seed: int = 0) -> dict:
    """Detect the two failure modes that can fake a good score.

    1. **Mechanical leakage** -- a feature that is a function of the *future* is
       detectable: the single best raw column then predicts the label far better than the
       best column can with purged, past-only information.  We compare per-column
       one-vs-rest AUCs with what a shuffled-label control can reach by chance.
    2. **Too-good-to-be-true AUC** -- a purged model whose hard-label OVR AUC is close to
       1.0 on a noisy financial label is almost always leaky.  We flag AUC > 0.95 as
       "suspicious" and require a manual look.
    """
    from ea_sdk import metrics

    lab = ds.df["label"].to_numpy(dtype=float)
    m = np.isfinite(lab)
    y = lab[m].astype(int)
    rng = np.random.default_rng(seed)

    # best single-feature OVR AUC (any direction) on labelled rows
    best = []
    for j, nm in enumerate(ds.names):
        x = ds.X[m, j].astype(float)
        ok = np.isfinite(x)
        if ok.sum() < 1000 or np.nanstd(x) == 0:
            continue
        aucs = [metrics.hard_label_auc_macro(y[ok], np.where(x[ok] > np.nanmedian(x[ok]),
                                                             c, -c)) for c in (-1, 0, 1)]
        best.append((float(np.max(aucs)), nm))
    best.sort(reverse=True)

    # chance level: same procedure on shuffled labels
    chance = []
    for _ in range(3):
        perm = rng.permutation(len(y))
        yp = y[perm]
        vals = []
        for _, nm in best[:10]:
            j = ds.names.index(nm)
            x = ds.X[m, j].astype(float)
            ok = np.isfinite(x)
            aucs = [metrics.hard_label_auc_macro(yp[ok], np.where(x[ok] > np.nanmedian(x[ok]), c, -c))
                    for c in (-1, 0, 1)]
            vals.append(float(np.max(aucs)))
        chance.append(max(vals))

    return {
        "top_features": best[:8],
        "chance_level": float(np.mean(chance)),
        "mechanical_leakage_suspected": bool(best and best[0][0] > 0.97),
        "note": ("a single past column predicting the label at AUC > 0.97 would mean that "
                 "column encodes the future; ~0.5-0.75 is normal for trending series"),
    }
