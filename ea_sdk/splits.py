"""Purged / embargoed time-series validation splits.

Every splitter works on **row positions** of an ordered frame and returns lists of
integer positions, so nothing is ever shuffled and the caller keeps full control
of which rows exist.  A split is a list of ``(train_pos, eval_pos)`` pairs.

Purging
-------
The label of row ``i`` depends on prices of rows ``i+1 .. i+H`` (a triple-barrier
label), so a training row is contaminated if its label window reaches into the
evaluation block.  For a training row at position ``t`` the horizon is known
offline, so we drop every training row with ``t + horizon > first_eval_pos``.
The generic :func:`purged_kfold` additionally accepts an ``embargo`` (rows
dropped right after each evaluation block, for serial correlation) and an
``event_end`` array (Lopez de Prado style purging on the true label exit time).

The guide's baseline is a chronological 80/20 split with a 600-row purge gap; the
splitters below generalise it to several non-overlapping evaluation blocks
(``count=1`` reproduces the baseline exactly).
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np

__all__ = [
    "walk_forward",
    "cpcv",
    "cpcv_paths",
    "describe_cpcv",
    "purged_kfold",
    "warmup_aligned_eval",
    "guide_baseline_split",
    "describe_splits",
]

Pair = Tuple[np.ndarray, np.ndarray]


def _positions(n: int, sel) -> np.ndarray:
    return np.asarray(sorted(int(p) for p in sel), dtype=int)


def walk_forward(
    n: int,
    count: int = 4,
    val_frac_total: float = 0.4,
    purge: int = 600,
    embargo: int = 0,
    expanding: bool = True,
    min_train: int = 2000,
    horizon: int = 0,
) -> List[Pair]:
    """Consecutive evaluation blocks over the last ``val_frac_total`` of the rows.

    Block ``k`` is evaluated with all rows before ``block_start - purge`` as
    training data (``expanding=True``) or with the most recent ``min_train`` rows
    before the purge (``expanding=False``, rolling window).
    """
    n = int(n)
    if count < 1:
        raise ValueError("count must be >= 1")
    tail = int(round(n * val_frac_total))
    tail = max(tail, count * 100)
    tail = min(tail, n)
    base = n - tail
    blocks = np.array_split(np.arange(base, n), count)
    pairs: List[Pair] = []
    for blk in blocks:
        if blk.size == 0:
            continue
        start, end = int(blk[0]), int(blk[-1]) + 1
        train_stop = start - purge
        if train_stop <= 0:
            continue
        train_start = 0 if expanding else max(0, train_stop - min_train)
        train = np.arange(train_start, train_stop)
        # purge by true label horizon as well (no-op when horizon <= purge)
        if horizon > 0:
            train = train[train + horizon <= start]
        evalp = np.arange(start, end)
        pairs.append((train, evalp))
        # embargo rows after the block are simply never selected as training data
        # because later blocks start after them; for expanding folds they would be
        # included in subsequent folds' training sets, which is correct (past data).
        _ = embargo
    return pairs


def purged_kfold(
    n: int,
    count: int = 5,
    purge: int = 600,
    embargo: int = 100,
    min_train: int = 2000,
    event_end: Sequence[int] | None = None,
) -> List[Pair]:
    """Lopez de Prado style purged K-fold over the whole series.

    Evaluation blocks are consecutive and non-overlapping; training rows whose
    label window reaches the evaluation block (``t + purge > start`` or, when
    ``event_end`` is given, ``event_end[t] > start``) are removed, and rows in the
    ``embargo`` window after a block are removed as well.
    """
    n = int(n)
    blocks = np.array_split(np.arange(n), count)
    ee = None if event_end is None else np.asarray(event_end, dtype=np.int64)
    pairs: List[Pair] = []
    for blk in blocks:
        start = int(blk[0])
        train = np.arange(0, start - purge)
        if train.size < min_train:
            continue
        if ee is not None:
            train = train[ee[train] <= start]
        pairs.append((train, blk))
    return pairs


def warmup_aligned_eval(eval_pos: Iterable[int], warmup: int = 288, score_start: int = 289) -> np.ndarray:
    """Return the positions of a self-contained block that are actually scored.

    The official replay treats the first ``warmup`` rows of an evaluation block as
    warm-up and starts scoring at 1-based row ``score_start`` (i.e. after 288 rows).
    """
    pos = np.asarray(sorted(int(p) for p in eval_pos), dtype=int)
    return pos[warmup:]


def guide_baseline_split(n: int, val_frac: float = 0.2, purge: int = 600) -> Tuple[np.ndarray, np.ndarray]:
    """Exactly the guide's snippet: 80/20 with a 600-row purge gap."""
    val_start = int(n * (1 - val_frac))
    train_end = val_start - purge
    return np.arange(0, train_end), np.arange(val_start, n)


def describe_splits(pairs: Sequence[Pair]) -> str:
    lines = []
    for k, (tr, ev) in enumerate(pairs):
        lines.append(
            f"  fold {k}: train [{tr[0]}..{tr[-1]}] n={tr.size} | "
            f"eval [{ev[0]}..{ev[-1]}] n={ev.size} (scored n={max(ev.size - 288, 0)})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------------
# combinatorial purged cross-validation (Lopez de Prado, AFML ch. 12)
# ---------------------------------------------------------------------------------
def cpcv(
    n: int,
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge: int = 600,
    embargo: int = 100,
    min_train: int = 2000,
) -> List[Pair]:
    """Every train/test combination of ``n_test_groups`` out of ``n_groups`` contiguous groups.

    Groups are contiguous blocks of rows.  For each combination the test set is the union of
    the chosen groups, and training rows are dropped when their label window
    (``t + purge``) reaches any test row *after* them, plus an ``embargo`` window after each
    test block.  Because labels only look forward, rows before a test block are kept when
    they end before it.

    The number of paths is ``C(n_groups, n_test_groups)``; each path covers
    ``n_groups`` / ``n_test_groups`` distinct test blocks, which is what makes the estimate
    far more robust than a single walk-forward split.
    """
    from itertools import combinations

    n = int(n)
    bounds = [(int(b[0]), int(b[-1]) + 1) for b in np.array_split(np.arange(n), n_groups)]
    pairs: List[Pair] = []
    for combo in combinations(range(n_groups), n_test_groups):
        test_blocks = [bounds[g] for g in sorted(combo)]
        test = np.concatenate([np.arange(a, b) for a, b in test_blocks])
        mask = np.zeros(n, dtype=bool)
        mask[test] = True
        train = np.arange(0, n)
        # purge: every training row whose label window touches a test row
        blocked = np.zeros(n, dtype=bool)
        for a, b in test_blocks:
            lo = max(0, a - purge)
            blocked[lo:b + embargo] = True          # the block itself + purge before + embargo after
        train = train[~blocked]
        if train.size < min_train:
            continue
        pairs.append((train, test))
    return pairs


def cpcv_paths(pairs: Sequence[Pair], n_groups: int) -> List[List[int]]:
    """Group the fold list above into test paths (all combos covering a block)."""
    by_block: dict = {}
    for i, (_, ev) in enumerate(pairs):
        key = int(ev[0])
        by_block.setdefault(key, []).append(i)
    return list(by_block.values())


def describe_cpcv(pairs: Sequence[Pair], n_groups: int) -> str:
    if not pairs:
        return "  (no CPCV folds)"
    test_sizes = [int(len(ev)) for _, ev in pairs]
    train_sizes = [int(len(tr)) for tr, _ in pairs]
    return (f"  CPCV: {len(pairs)} folds over {n_groups} groups; "
            f"train n: {min(train_sizes)}..{max(train_sizes)}, test n: {min(test_sizes)}..{max(test_sizes)}")
