"""Circular moving-block, cluster-t, and Rademacher wild-cluster paired bootstrap utilities."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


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

    blocks = []
    valid_len = sum(int(s.size) for s in valid_segs)
    for seg in valid_segs:
        L = seg.size
        dbl = np.concatenate([seg, seg[: bl - 1]])
        for s in range(L):
            blocks.append(dbl[s : s + bl])
    block_arr = np.asarray(blocks, dtype=np.float64)
    block_means = block_arr.mean(axis=1)
    n_pool = block_means.size
    n_draw = max(int(np.ceil(valid_len / bl)), 1)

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
    Small-sample cluster inference over shock episodes grouped by ``cluster_ids``:
      * ``ci_lo, ci_hi``: cluster percentile bootstrap 95% CI
      * ``t_ci_lo, t_ci_hi``: cluster-weighted Student-t (df = G - 1) 95% CI
      * ``wild_ci_lo, wild_ci_hi``: Rademacher wild-cluster bootstrap 95% CI
    """
    la = np.asarray(ep_loss_a, dtype=np.float64)
    lb = np.asarray(ep_loss_b, dtype=np.float64)
    cl = np.asarray(cluster_ids)
    ok = np.isfinite(la) & np.isfinite(lb)
    la, lb, cl = la[ok], lb[ok], cl[ok]
    if la.size == 0:
        return {"mean": 0.0, "ci_lo": None, "ci_hi": None, "t_ci_lo": None, "t_ci_hi": None, "wild_ci_lo": None, "wild_ci_hi": None, "n_clusters": 0}
    uniq = np.unique(cl)
    G = int(uniq.size)
    c_sums = np.array([float(np.sum(la[cl == u] - lb[cl == u])) for u in uniq], dtype=np.float64)
    c_cnts = np.array([float(np.sum(cl == u)) for u in uniq], dtype=np.float64)
    tot_n = max(float(c_cnts.sum()), 1.0)
    mean_val = float(c_sums.sum() / tot_n)
    if G < 3:
        return {"mean": mean_val, "ci_lo": None, "ci_hi": None, "t_ci_lo": None, "t_ci_hi": None, "wild_ci_lo": None, "wild_ci_hi": None, "n_clusters": G}

    # 1. Standard percentile cluster bootstrap
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, G, size=(n_boot, G))
    tot_sum = c_sums[draw].sum(axis=1)
    tot_cnt = np.maximum(c_cnts[draw].sum(axis=1), 1.0)
    boots = tot_sum / tot_cnt
    lo, hi = np.quantile(boots, [0.025, 0.975])

    # 2. Student-t (df = G - 1) cluster-level SE using Liang-Zeger CR1 score residuals
    w_k = c_cnts / tot_n
    c_means = c_sums / np.maximum(c_cnts, 1.0)
    # Variance estimator with small-cluster inflation G / (G - 1)
    se = float(np.sqrt((G / max(G - 1, 1)) * float(np.sum((w_k * (c_means - mean_val)) ** 2))))
    t_crit = float(stats.t.ppf(0.975, df=G - 1))
    t_lo = mean_val - t_crit * se
    t_hi = mean_val + t_crit * se

    # 3. Rademacher wild cluster bootstrap (resampling +-1 cluster signs)
    resid_k = c_sums - c_cnts * mean_val
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, G))
    # CR1 finite-cluster adjustment sqrt(G / (G - 1))
    wild_boots = mean_val + math.sqrt(G / max(G - 1, 1)) * (signs @ resid_k) / tot_n
    w_lo, w_hi = np.quantile(wild_boots, [0.025, 0.975])

    return {
        "mean": mean_val,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "t_ci_lo": float(t_lo),
        "t_ci_hi": float(t_hi),
        "wild_ci_lo": float(w_lo),
        "wild_ci_hi": float(w_hi),
        "n_clusters": G,
    }
