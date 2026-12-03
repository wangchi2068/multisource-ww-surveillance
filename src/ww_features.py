"""Strictly causal wastewater feature construction.

Absolute prohibitions (asserted by the test-suite)
-------------------------------------------------
* No centred smoother.  ``vorhersage`` / ``obere_schranke`` / ``untere_schranke`` from
  ``amelag_aggregierte_kurve.tsv`` are produced by a GAM fitted on the complete series
  and therefore leak the future into every point.  They are never read here.
* No backward filling, no interpolation across a gap, and no ``np.convolve(..., 'same')``
  style centred filter.  Every derived quantity at index ``i`` depends only on indices
  ``<= i``.
* ``trailing_mean`` is a **backward** moving average (window ends at ``i``), which is
  causal; ``growth`` is a **backward** log-slope, likewise causal.

All features are computed on the *as-of* aligned wastewater series: for clinical
calendar day ``t`` the value used is the freshest AMELAG week that is already published
at ``t`` (see ``data_loader.align_ww_to_clinical``).  That alignment is itself causal, so
feature building on top of it cannot leak.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

LOG_FLOOR = 1.0  # gene copies / L; below this the log is dominated by measurement noise


def log10_load(load: np.ndarray, floor: float = LOG_FLOOR) -> np.ndarray:
    """``log10(max(load, floor))`` — pointwise, hence trivially causal."""
    v = np.asarray(load, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    out[ok] = np.log10(np.maximum(v[ok], floor))
    return out


def trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Backward (causal) moving average over the last ``window`` observations inclusive.

    ``out[i] = nanmean(x[i-window+1 : i+1])``.  Values are *not* forward-filled: an
    entry stays ``nan`` until ``window`` finite observations have accumulated.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    out = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = x[lo : i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = float(seg.mean())
    return out


def trailing_growth(x: np.ndarray, window: int) -> np.ndarray:
    """Causal log-slope per step, fitted only on ``x[i-window+1 : i+1]``.

    Returns the OLS slope of ``x`` on the local index (units: log10 per step) using the
    last ``window`` finite observations ending exactly at ``i``.  This is the
    "14 d causal growth rate" used by ``WW-CL`` when ``window == 14``.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    out = np.full(n, np.nan)
    if window < 2:
        raise ValueError("window must be >= 2")
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = x[lo : i + 1]
        ok = np.isfinite(seg)
        if ok.sum() < 3:
            continue
        idx = np.arange(seg.size, dtype=np.float64)[ok]
        vals = seg[ok]
        vc = vals - vals.mean()
        den = float(((idx - idx.mean()) ** 2).sum())
        if den <= 0:
            continue
        out[i] = float((vc * (idx - idx.mean())).sum() / den)
    return out


def trailing_sd(x: np.ndarray, window: int) -> np.ndarray:
    """Causal backward rolling standard deviation (ddof=1)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    out = np.full(n, np.nan)
    for i in range(n):
        lo = max(0, i - window + 1)
        seg = x[lo : i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 2:
            out[i] = float(seg.std(ddof=1))
    return out


def build_ww_features(
    ww_asof_log: np.ndarray,
    smooth_window: int = 7,
    growth_window: int = 14,
) -> Dict[str, np.ndarray]:
    """Assemble the causal wastewater feature block.

    Parameters
    ----------
    ww_asof_log
        Daily grid of ``log10`` viral load already aligned *as-of* each clinical day
        (forward-held but never backward-filled: see ``align_ww_to_clinical``).
    smooth_window
        Length of the backward moving average (default 7 = 1 AMELAG week, matching the
        native weekly cadence).
    growth_window
        Length of the backward OLS growth window (default 14 d = 2 AMELAG weeks).

    Returns
    -------
    dict with
        ``log_raw``        as-of log10 load (piecewise constant between publications)
        ``log_smooth``     backward 7 d mean
        ``growth14``       backward 14 d OLS slope (log10 / day)
        ``sd14``           backward 14 d sd of ``log_raw``
        ``log_level_z``    ``(log_smooth - trailing_mean(log_smooth, 56)) / sd``
    """
    x = np.asarray(ww_asof_log, dtype=np.float64)
    smooth = trailing_mean(x, smooth_window)
    g14 = trailing_growth(x, growth_window)
    sd14 = trailing_sd(x, growth_window)
    base = trailing_mean(smooth, 8 * smooth_window)
    base_sd = trailing_sd(smooth, 8 * smooth_window)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (smooth - base) / np.where(base_sd > 1e-9, base_sd, np.nan)
    return {
        "log_raw": x.copy(),
        "log_smooth": smooth,
        "growth14": g14,
        "sd14": sd14,
        "log_level_z": z,
    }
