"""Moving-block bootstrap confidence intervals and episode-clustered uncertainty utilities."""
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
    Pairwise moving-block bootstrap on daily/weekly differential `loss_a - loss_b`
    (negative favors `a`). Inputs may be `(T,)` or `(N, T)`.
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

    # Collapse across regions per calendar step where at least 1 unit is active
    col_ok = m.any(axis=0)
    cols = np.where(col_ok)[0]
    if cols.size < 4:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_steps": 0}
    diff_t = np.array([float(np.mean(a[m[:, c], c] - b[m[:, c], c])) for c in cols], dtype=np.float64)
    n_t = diff_t.size
    bl = min(int(block_len), max(n_t // 2, 1))
    n_blocks = max(int(np.ceil(n_t / bl)), 1)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    starts_max = max(n_t - bl + 1, 1)
    for bi in range(n_boot):
        idx_st = rng.integers(0, starts_max, size=n_blocks)
        sampled = np.concatenate([diff_t[s : s + bl] for s in idx_st])[:n_t]
        boots[bi] = float(sampled.mean())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean": float(diff_t.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n_steps": int(n_t), "block_len": int(bl)}
