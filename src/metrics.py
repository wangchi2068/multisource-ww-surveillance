"""Scoring utilities: pinball loss, conformal coverage, RMSE/MAE, lead time."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def pinball(y: np.ndarray, q: np.ndarray, level: float) -> float:
    """Mean pinball (quantile) loss for the ``level`` quantile forecast ``q``."""
    y = np.asarray(y, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    d = y - q
    return float(np.mean(np.maximum(level * d, (level - 1.0) * d)))


def interval_coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean((y >= lo) & (y <= hi)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def bias(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.asarray(p, float) - np.asarray(y, float)))


def log_ratio_error(y: np.ndarray, p: np.ndarray, eps: float = 1.0) -> float:
    """Level-free trajectory fidelity: mean |ln((p+eps)/(y+eps))| in natural log units."""
    y = np.asarray(y, float) + eps
    p = np.asarray(p, float) + eps
    return float(np.mean(np.abs(np.log(p / y))))


def relative_rmse(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float)
    return float(np.sqrt(np.mean(((np.asarray(p, float) - y) / np.maximum(y, 1.0)) ** 2)))


def bootstrap_ci(
    values: np.ndarray,
    stat=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261203,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI of ``stat`` over a 1-D sample."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, v.size, v.size)
        boots[b] = stat(v[idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(stat(v)), float(lo), float(hi)


def paired_dm_test_pvalue(err_a: np.ndarray, err_b: np.ndarray) -> float:
    """Two-sided Diebold-Mariano-style test on squared-error differentials (normal approx)."""
    d = np.asarray(err_a, float) ** 2 - np.asarray(err_b, float) ** 2
    d = d[np.isfinite(d)]
    n = d.size
    if n < 8:
        return float("nan")
    mu = d.mean()
    var = d.var(ddof=1)
    if var <= 0:
        return 1.0 if abs(mu) < 1e-12 else 0.0
    stat = mu / np.sqrt(var / n)
    from scipy.stats import norm

    return float(2.0 * (1.0 - norm.cdf(abs(stat))))


def summarize_nowcast(
    truth: np.ndarray,
    point: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    mask: np.ndarray | None = None,
) -> Dict[str, float]:
    """Bundle all nowcast metrics in a JSON-serialisable dict."""
    y = np.asarray(truth, float)
    p = np.asarray(point, float)
    mask = np.ones_like(y, dtype=bool) if mask is None else np.asarray(mask, bool)
    keep = mask & np.isfinite(y) & np.isfinite(p)
    if keep.sum() == 0:
        return {"n": 0}
    y, p = y[keep], p[keep]
    l, h = np.asarray(lo, float)[keep], np.asarray(hi, float)[keep]
    ly, lp = np.log(y + 1.0), np.log(p + 1.0)
    ll, lh = np.log(l + 1.0), np.log(h + 1.0)
    return {
        "n": int(keep.sum()),
        "rmse": rmse(y, p),
        "mae": mae(y, p),
        "bias": bias(y, p),
        "rel_rmse": relative_rmse(y, p),
        "log_ratio_err": log_ratio_error(y, p),
        "pinball_0.05": pinball(y, l, 0.05),
        "pinball_0.50": pinball(y, p, 0.50),
        "pinball_0.95": pinball(y, h, 0.95),
        "pinball_avg": float(np.mean([pinball(y, l, 0.05), pinball(y, p, 0.50), pinball(y, h, 0.95)])),
        "coverage_90": interval_coverage(y, l, h),
        "coverage_90_log": interval_coverage(ly, ll, lh),
        "mean_interval_width": float(np.mean(h - l)),
        "mean_rel_interval_width": float(np.mean((h - l) / np.maximum(y, 1.0))),
    }
