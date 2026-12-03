"""Circular moving-block and episode-clustered paired bootstrap uncertainty utilities."""
from __future__ import annotations

import numpy as np


def moving_block_bootstrap_diff(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    mask: np.ndarray | None = None,
    block_len: int = 28,
    n_boot: int = 2000,
    seed: int = 20261203,
) -> dict:
    """
    Pairwise circular moving-block bootstrap on daily/weekly differential ``loss_a - loss_b``
    (negative favors ``a``). Inputs may be ``(T,)`` or ``(N, T)``.

    Never stitches across calendar gaps: splits active columns ``cols`` whenever
    ``cols[j+1] - cols[j] > 1`` and samples circular blocks only from contiguous segments
    of length >= ``block_len``. If no contiguous segment reaches ``block_len``, returns
    ``ci_lo=None, ci_hi=None, insufficient_span=True`` rather than silently clamping.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
        b = b[None, :]
    m = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        mk = np.asarray(mask, dtype=bool)
        if mk.ndim == 1:
            mk = np.broadcast_to(mk[None, :], a.shape)
        m &= mk

    col_ok = m.any(axis=0)
    cols = np.where(col_ok)[0]
    if cols.size < 4:
        return {"mean": 0.0, "ci_lo": None, "ci_hi": None, "n_steps": 0, "block_len": int(block_len), "insufficient_span": True}

    diff_t = np.array([float(np.mean(a[m[:, c], c] - b[m[:, c], c])) for c in cols], dtype=np.float64)
    n_t = int(diff_t.size)
    mean_val = float(diff_t.mean())
    bl = int(block_len)

    # Partition into contiguous calendar segments so disjoint windows (e.g. multi-year holidays) never stitch
    splits = np.where(np.diff(cols) > 1)[0] + 1
    segs = np.split(diff_t, splits)
    valid_segs = [s for s in segs if s.size >= bl]
    if not valid_segs:
        return {
            "mean": mean_val,
            "ci_lo": None,
            "ci_hi": None,
            "n_steps": n_t,
            "block_len": bl,
            "insufficient_span": True,
        }

    # Build all circular blocks of length `bl` per valid contiguous segment
    blocks = []
    for seg in valid_segs:
        L = seg.size
        dbl = np.concatenate([seg, seg[: bl - 1]])
        for s in range(L):
            blocks.append(dbl[s : s + bl])
    block_arr = np.asarray(blocks, dtype=np.float64)  # (n_pool, bl)
    block_means = block_arr.mean(axis=1)
    n_pool = block_means.size
    n_draw = max(int(np.ceil(n_t / bl)), 1)

    rng = np.random.default_rng(seed)
    idx_draw = rng.integers(0, n_pool, size=(n_boot, n_draw))
    boots = block_means[idx_draw].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "mean": mean_val,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_steps": n_t,
        "block_len": bl,
        "insufficient_span": False,
    }


def episode_clustered_bootstrap_diff(
    ep_loss_a: np.ndarray,
    ep_loss_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261203,
) -> dict:
    """
    Paired cluster bootstrap over shock episodes grouped by ``cluster_ids`` (e.g., calendar
    start date ``S`` shared across 16 states or individual episode IDs), weighted by valid count.
    """
    la = np.asarray(ep_loss_a, dtype=np.float64)
    lb = np.asarray(ep_loss_b, dtype=np.float64)
    cl = np.asarray(cluster_ids)
    ok = np.isfinite(la) & np.isfinite(lb)
    la, lb, cl = la[ok], lb[ok], cl[ok]
    if la.size == 0:
        return {"mean": 0.0, "ci_lo": None, "ci_hi": None, "n_clusters": 0}
    uniq = np.unique(cl)
    c_sums = np.array([float(np.sum(la[cl == u] - lb[cl == u])) for u in uniq], dtype=np.float64)
    c_cnts = np.array([float(np.sum(cl == u)) for u in uniq], dtype=np.float64)
    mean_val = float(c_sums.sum() / max(c_cnts.sum(), 1.0))
    if uniq.size < 3:
        return {"mean": mean_val, "ci_lo": None, "ci_hi": None, "n_clusters": int(uniq.size)}
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, uniq.size, size=(n_boot, uniq.size))
    tot_sum = c_sums[draw].sum(axis=1)
    tot_cnt = np.maximum(c_cnts[draw].sum(axis=1), 1.0)
    boots = tot_sum / tot_cnt
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "mean": mean_val,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_clusters": int(uniq.size),
    }
