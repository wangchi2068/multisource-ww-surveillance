"""
Multi-source wastewater + clinical reporting-triangle nowcasting engine.

Causal guarantees:
  * Every feature, chain-ladder estimate, residual-space ridge blend, channel-health
    monitor, shrinkage wastewater elasticity, and Dual-Bank conformal governor on
    calendar day ``c`` uses ONLY arrivals ``t + d <= c``, wastewater measurements
    available as of ``c`` (default 7d publication lag, raw logs only), and finalized
    truth ``t <= c - 80``.
  * A single retrospective helper (``label_waves``) is clearly labelled and used only
    to summarize historical wave timing in descriptive diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # package-relative vs. flat sys.path import
    from . import metrics as M
    from . import ww_features as F
except ImportError:  # pragma: no cover
    import metrics as M  # type: ignore
    import ww_features as F  # type: ignore

EPS = 1e-9


# ======================================================================================
# Causal clinical reporting-triangle utilities
# ======================================================================================
def build_nowcast_targets(triangle: Dict[str, np.ndarray], horizon: int = 21) -> Dict[str, np.ndarray]:
    """7-day rolling-sum targets: horizon-matured ``S_obs_h`` vs. finalized ``S_true``."""
    cum = np.asarray(triangle["cum"], np.float64)
    y_obs_h = np.asarray(triangle["y_obs_h"], np.float64)
    y_final = np.asarray(triangle["y_final"], np.float64)
    n = cum.shape[0]
    S_obs_h = np.full(n, np.nan)
    S_true = np.full(n, np.nan)
    partial = np.full((n, horizon + 1), np.nan)
    for c in range(6, n):
        S_obs_h[c] = float(np.sum(y_obs_h[c - 6 : c + 1]))
        S_true[c] = float(np.nansum(y_final[c - 6 : c + 1]))
        for u in range(horizon + 1):
            if c - u >= 0:
                partial[c, u] = cum[c - u, min(u, horizon)]
    return {"S_obs_h": S_obs_h, "S_true": S_true, "partial": partial,
            "y_obs_h": y_obs_h, "y_final": y_final, "cum": cum}


def observable_partial_sum(targets: Dict[str, np.ndarray], c: int) -> float:
    """Sum over trailing 7 days of already-reported clinical arrivals (physical floor)."""
    p = targets["partial"][c, :7]
    p = p[np.isfinite(p)]
    return float(max(0.0, p.sum())) if p.size else 0.0


def estimate_completeness(
    cum: np.ndarray, dow: np.ndarray, c: int, horizon: int,
    train_win: int = 90, weekday: bool = True, prior_strength: float = 20.0,
) -> Dict[str, np.ndarray]:
    """Causal delay-completeness ``F[u] = cum[:, u] / cum[:, H]`` on ``t <= c - horizon``."""
    m_end = c - horizon
    m_start = max(0, m_end - train_win)
    if m_end <= m_start + 5:
        return {"F": np.full(horizon + 1, np.nan), "F_wd": np.full((7, horizon + 1), np.nan)}
    seg = cum[m_start:m_end]
    denom = float(np.maximum(seg[:, -1], 0.0).sum()) + 1.0
    F_pool = np.clip((seg.sum(axis=0) + 0.5) / denom, 0.03, 1.0)
    F_wd = np.repeat(F_pool[None, :], 7, axis=0)
    if weekday:
        wd = dow[m_start:m_end]
        for k in range(7):
            m = wd == k
            if m.sum() < 5:
                continue
            seg_k = seg[m]
            pooled_k = (seg_k.sum(axis=0) + 0.5) / (np.maximum(seg_k[:, -1], 0.0).sum() + 1.0)
            n_k = float(m.sum())
            wt = n_k / (n_k + prior_strength)
            F_wd[k] = np.clip(wt * pooled_k + (1.0 - wt) * F_pool, 0.03, 1.0)
    return {"F": F_pool, "F_wd": np.clip(F_wd, 0.03, 1.0)}


def chain_ladder_point(cum: np.ndarray, dow: np.ndarray, c: int, F_wd: np.ndarray, horizon: int = 21) -> float:
    """``CL-7d``: inflate diagonal partial counts by causal weekday completeness."""
    if not np.isfinite(F_wd).all():
        return float("nan")
    s = 0.0
    for u in range(7):
        t = c - u
        if t < 0:
            return float("nan")
        y = max(cum[t, u], 0.0)
        f = max(F_wd[int(dow[t]) % 7, u], 0.03)
        s += max((y + 0.5) / f - 0.5, y)
    return float(s)


def _ridge(X: np.ndarray, y: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Standardize + center + ridge-solve. Returns ``(x_mean, x_sd, coef, y_mean)``."""
    xm = X.mean(axis=0)
    xs = X.std(axis=0)
    xs = np.where(xs > 1e-9, xs, 1.0)
    Xs = (X - xm) / xs
    ym = float(y.mean())
    A = Xs.T @ Xs + lam * np.eye(X.shape[1])
    b = Xs.T @ (y - ym)
    coef = np.linalg.solve(A, b)
    return xm, xs, coef, ym


def _ridge_pred(X: np.ndarray, xm: np.ndarray, xs: np.ndarray, coef: np.ndarray, ym: float) -> np.ndarray:
    return ((X - xm) / xs) @ coef + ym


# ======================================================================================
# Reporting-shock injectors (reporting artifacts only -- ground truth untouched)
# ======================================================================================
def apply_reporting_freeze(arrivals: np.ndarray, freeze_start: int, freeze_len: int,
                           retention: float = 0.0) -> Dict[str, np.ndarray]:
    """Simulate a clinical reporting freeze over report dates ``[freeze_start, freeze_start + freeze_len)``."""
    arr = np.array(arrivals, dtype=np.float64, copy=True)
    H = arr.shape[1] - 1
    if freeze_len > H:
        raise ValueError("freeze_len must be <= reporting-delay horizon")
    dump_day = freeze_start + freeze_len
    for t in range(arr.shape[0]):
        for d in range(H + 1):
            rd = t + d
            if freeze_start <= rd < dump_day:
                kept = math.floor(arr[t, d] * retention) if arr[t, d] >= 0 else 0.0
                moved = arr[t, d] - kept
                arr[t, d] = kept
                d_new = dump_day - t
                if 0 <= d_new <= H:
                    arr[t, d_new] += moved
    return {"arrivals": arr, "freeze_start": np.asarray(freeze_start),
            "freeze_len": np.asarray(freeze_len), "retention": np.asarray(retention)}


def apply_ascertainment_drop(arrivals: np.ndarray, drop_start: int, factor: float = 0.5) -> Dict[str, np.ndarray]:
    """Persistent ascertainment step-drop: arrivals at ``t + d >= drop_start`` multiply by ``factor``."""
    arr = np.array(arrivals, dtype=np.float64, copy=True)
    H = arr.shape[1] - 1
    for t in range(arr.shape[0]):
        for d in range(H + 1):
            if t + d >= drop_start:
                arr[t, d] *= factor
    return {"arrivals": arr, "drop_start": np.asarray(drop_start), "factor": np.asarray(factor)}


# ======================================================================================
# Channel-health monitors (Monitor 1: weekday-paused dead-day CUSUM; Monitor 2: MAD-standardized)
# ======================================================================================
@dataclass
class MonitorConfig:
    dead_gate: float = 20.0
    dead_tol: float = 0.15
    freeze_slack: float = 0.35
    freeze_h: float = 1.60
    freeze_ref_weeks: int = 8
    recov_ratio: float = 0.35
    recov_persist: int = 2
    asc_h: float = 0.52
    asc_z_h: float = 3.05
    asc_mad_floor: float = 0.14
    asc_persist: int = 7
    asc_lag: int = 14
    asc_max_dwell: int = 45
    asc_base_lo: int = 150
    asc_base_hi: int = 21


@dataclass
class ChannelHealth:
    state: np.ndarray
    freeze_stat: np.ndarray
    freeze_cusum: np.ndarray
    discrepancy: np.ndarray
    asc_shift: np.ndarray
    asc_z: np.ndarray
    asc_rho: np.ndarray
    detect_idx: List[int] = field(default_factory=list)


def monitor_clinical_channel(
    targets: Dict[str, np.ndarray],
    arrivals: np.ndarray,
    dow: np.ndarray,
    horizon: int = 21,
    cfg: Optional[MonitorConfig] = None,
    cl_point: Optional[np.ndarray] = None,
    ww_bridge: Optional[np.ndarray] = None,
    ww_smooth: Optional[np.ndarray] = None,
    beta_tr: Optional[np.ndarray] = None,
) -> ChannelHealth:
    """Strictly causal clinical-channel integrity monitor.

    Monitor 1 (weekday-paused dead-day inflow CUSUM):
        Computes ``inflow[c] = sum_{d=0..H} max(arrivals[c-d, d], 0)`` and compares against
        same-weekday trailing median over ``freeze_ref_weeks``. When ``med >= dead_gate``,
        ``s_cus = max(0, s_cus + d_c - freeze_slack)``; on ungated weekends/low-volume days,
        ``s_cus`` pauses unchanged (preventing weekend erasure of Friday freezes). Fires
        immediately when ``s_cus >= freeze_h``.

    Monitor 2 (14d wastewater-adjusted step-change persistence monitor):
        Monitors 5d smoothed 14d step changes ``d_asc[c] = (log1p(CL[c]) - log1p(CL[c-14])) - beta * ln(10) * (w1[c] - w1[c-14])``
        against causal baseline ``[c - asc_base_lo, c - asc_base_hi)``. Requires BOTH ``sm[c] < -asc_h`` AND
        standardized ``asc_z < -asc_z_h`` for ``asc_persist`` consecutive days, locking pre-collapse anchor
        at ``c - asc_persist - 4`` to track ``asc_rho``.
    """
    cfg = cfg or MonitorConfig()
    n = arrivals.shape[0]
    inflow = np.zeros(n, dtype=np.float64)
    for c in range(n):
        s = 0.0
        for d in range(horizon + 1):
            t = c - d
            if t >= 0:
                s += max(float(arrivals[t, d]), 0.0)
        inflow[c] = s

    flag = np.zeros(n, dtype=np.float64)
    gated = np.zeros(n, dtype=bool)
    lr = np.full(n, np.nan)
    recov_ok = np.zeros(n, dtype=bool)
    for c in range(n):
        k = int(dow[c]) % 7
        vals = [inflow[t] for t in range(max(0, c - 7 * cfg.freeze_ref_weeks), c) if int(dow[t]) % 7 == k]
        if len(vals) < 5:
            continue
        med = float(np.median(vals))
        rat = inflow[c] / max(med, 1e-9)
        if med >= cfg.dead_gate:
            gated[c] = True
            lr[c] = math.log((inflow[c] + 1.0) / (med + 1.0))
            if rat < cfg.dead_tol:
                flag[c] = 1.0
            if rat >= cfg.recov_ratio:
                recov_ok[c] = True
        else:
            if inflow[c] >= max(1.0, cfg.recov_ratio * med):
                recov_ok[c] = True

    disc = np.full(n, np.nan)
    if cl_point is not None and ww_bridge is not None:
        for c in range(n):
            if np.isfinite(cl_point[c]) and np.isfinite(ww_bridge[c]) and ww_bridge[c] > 0:
                disc[c] = math.log1p(max(float(cl_point[c]), 0.0)) - math.log1p(float(ww_bridge[c]))

    # 14-day wastewater-adjusted log step-change Delta_asc[c] (immune to multi-month regression drift)
    lag_d = int(cfg.asc_lag)
    d_asc = np.full(n, np.nan)
    if cl_point is not None and ww_smooth is not None:
        for c in range(lag_d, n):
            if np.isfinite(cl_point[c]) and np.isfinite(cl_point[c - lag_d]) and np.isfinite(ww_smooth[c]) and np.isfinite(ww_smooth[c - lag_d]):
                bv = float(beta_tr[c]) if (beta_tr is not None and np.isfinite(beta_tr[c])) else 0.75
                d_asc[c] = (math.log1p(max(float(cl_point[c]), 0.0)) - math.log1p(max(float(cl_point[c - lag_d]), 0.0))) - bv * math.log(10.0) * float(ww_smooth[c] - ww_smooth[c - lag_d])

    sm = F.trailing_mean(d_asc, 5)
    sm_br = F.trailing_mean(disc, 5)
    asc_shift = np.full(n, np.nan)
    asc_z = np.full(n, np.nan)
    asc_rho = np.full(n, np.nan)
    for c in range(n):
        lo = max(0, c - cfg.asc_base_lo)
        hi = max(0, c - cfg.asc_base_hi)
        if hi - lo >= 25 and np.isfinite(sm[c]):
            base = sm[lo:hi]
            base = base[np.isfinite(base)]
            if base.size >= 25:
                med_b = float(np.median(base))
                sc_b = max(1.4826 * float(np.median(np.abs(base - med_b))), float(np.std(base)), cfg.asc_mad_floor)
                asc_shift[c] = sm[c] - med_b
                asc_z[c] = asc_shift[c] / sc_b
        lo_br = max(0, c - cfg.asc_base_lo)
        hi_br = max(0, c - 28)
        if hi_br - lo_br >= 25 and np.isfinite(sm_br[c]):
            b_br = sm_br[lo_br:hi_br]
            b_br = b_br[np.isfinite(b_br)]
            if b_br.size >= 25:
                asc_rho[c] = float(np.exp(np.clip(sm_br[c] - float(np.median(b_br)), -3.0, 3.0)))

    state = np.zeros(n, dtype=np.int64)
    cusum = np.zeros(n)
    detect_idx: List[int] = []
    s_cus = 0.0
    cur = 0
    asc_run = 0
    recov_run = 0
    anc_c = -1
    anc_cl = np.nan
    anc_w = np.nan
    anc_b = 0.75
    for c in range(n):
        if gated[c]:
            s_cus = max(0.0, s_cus + flag[c] - cfg.freeze_slack)
        elif recov_ok[c]:
            s_cus = max(0.0, s_cus - cfg.freeze_slack)
        cusum[c] = s_cus
        if cur != 2:
            if np.isfinite(sm[c]) and np.isfinite(asc_z[c]) and sm[c] < -cfg.asc_h and asc_z[c] < -cfg.asc_z_h:
                asc_run += 1
            else:
                asc_run = 0
        else:
            gap = (
                (math.log1p(max(float(cl_point[c]), 0.0)) - math.log1p(max(anc_cl, 0.0)))
                - anc_b * math.log(10.0) * float(ww_smooth[c] - anc_w)
                if (cl_point is not None and ww_smooth is not None and np.isfinite(cl_point[c]) and np.isfinite(ww_smooth[c]) and np.isfinite(anc_cl) and np.isfinite(anc_w))
                else np.nan
            )
            if np.isfinite(gap):
                asc_rho[c] = float(np.exp(np.clip(gap, -3.0, 3.0)))
            if (np.isfinite(gap) and gap > -0.45 * cfg.asc_h) or (c - anc_c > cfg.asc_max_dwell):
                cur = 0
                s_cus = 0.0
                asc_run = 0
        if recov_ok[c]:
            recov_run += 1
        else:
            recov_run = 0

        if cur == 0:
            if s_cus >= cfg.freeze_h - 1e-12:
                cur = 1
                detect_idx.append(int(c))
                s_cus = 0.0
                recov_run = 0
            elif asc_run >= cfg.asc_persist:
                cur = 2
                detect_idx.append(int(c))
                anc_c = max(0, c - cfg.asc_persist - 4)
                anc_cl = float(cl_point[anc_c]) if (cl_point is not None and np.isfinite(cl_point[anc_c])) else np.nan
                anc_w = float(ww_smooth[anc_c]) if (ww_smooth is not None and np.isfinite(ww_smooth[anc_c])) else np.nan
                anc_b = float(beta_tr[c]) if (beta_tr is not None and np.isfinite(beta_tr[c])) else 0.75
        elif cur == 1:
            if recov_run >= cfg.recov_persist:
                cur = 0
                s_cus = 0.0
            elif asc_run >= cfg.asc_persist + 4:
                cur = 2
                detect_idx.append(int(c))
                anc_c = max(0, c - cfg.asc_persist - 4)
                anc_cl = float(cl_point[anc_c]) if (cl_point is not None and np.isfinite(cl_point[anc_c])) else np.nan
                anc_w = float(ww_smooth[anc_c]) if (ww_smooth is not None and np.isfinite(ww_smooth[anc_c])) else np.nan
                anc_b = float(beta_tr[c]) if (beta_tr is not None and np.isfinite(beta_tr[c])) else 0.75
        state[c] = cur
    return ChannelHealth(
        state=state, freeze_stat=lr, freeze_cusum=cusum, discrepancy=disc,
        asc_shift=asc_shift, asc_z=asc_z, asc_rho=asc_rho, detect_idx=sorted(set(detect_idx)),
    )


# ======================================================================================
# Core point models (CL-7d, Stage (a) WW-Only bridge, Stage (b) WW-CL residual blend)
# ======================================================================================
@dataclass
class ModuleAConfig:
    horizon: int = 21
    min_c: int = 60
    train_win: int = 120
    lam_blend: float = 3.0
    lam_bridge: float = 0.5
    min_train: int = 25
    ww_smooth: int = 7
    ww_growth: int = 14
    ww_pub_lag: int = 7


@dataclass
class ArmOutput:
    name: str
    point: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    state: np.ndarray
    extra: Dict[str, np.ndarray] = field(default_factory=dict)


def compute_cl_anchor(triangle: Dict[str, np.ndarray], cfg: ModuleAConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Causal ``CL-7d`` chain-ladder anchor over the calendar."""
    cum = np.asarray(triangle["cum"], np.float64)
    dow = np.asarray(triangle["dow"], np.int64)
    n = cum.shape[0]
    cl = np.full(n, np.nan)
    for c in range(cfg.min_c, n):
        est = estimate_completeness(cum, dow, c, cfg.horizon, train_win=90, weekday=True)
        cl[c] = chain_ladder_point(cum, dow, c, est["F_wd"], cfg.horizon)
    return cl, cum


def compute_causal_models(
    triangle: Dict[str, np.ndarray],
    ww_log_asof: np.ndarray,
    cfg: Optional[ModuleAConfig] = None,
    cl_anchor: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Stages (a) WW level bridge ``Y ~ (w1, w2)`` and (b) residual blend ``Y - A ~ (w1, w2)``."""
    cfg = cfg or ModuleAConfig()
    H = cfg.horizon
    n = np.asarray(triangle["cum"]).shape[0]
    cum = np.asarray(triangle["cum"], np.float64)
    tri_now = dict(triangle)
    tri_now["cum"] = cum
    tri_now["y_obs_h"] = cum[:, -1].copy()
    tgt = build_nowcast_targets(tri_now, H)
    Y = np.log1p(np.maximum(tgt["S_obs_h"], 0.0))
    cl = cl_anchor if cl_anchor is not None else compute_cl_anchor(triangle, cfg)[0]
    A = np.log1p(np.maximum(cl, 0.0))

    wwf = F.build_ww_features(np.asarray(ww_log_asof, np.float64), cfg.ww_smooth, cfg.ww_growth)
    w1, w2 = wwf["log_smooth"], wwf["growth14"]

    bridge = np.full(n, np.nan)
    blend = np.full(n, np.nan)
    corr_term = np.full(n, np.nan)
    blend_coef = np.full((n, 2), np.nan)
    bridge_coef = np.full((n, 2), np.nan)

    for c in range(cfg.min_c, n):
        m_end = c - H
        m_start = max(cfg.min_c, m_end - cfg.train_win)
        if m_end - m_start < cfg.min_train:
            continue
        idx = np.arange(m_start, m_end)
        has_ww = np.isfinite(w1[idx]) & np.isfinite(w2[idx]) & np.isfinite(Y[idx])
        # Stage (a): direct WW level bridge Y ~ (w1, w2)
        iw = idx[has_ww]
        if iw.size >= cfg.min_train and np.isfinite(w1[c]) and np.isfinite(w2[c]):
            xm, xs, coef, ym = _ridge(np.column_stack([w1[iw], w2[iw]]), Y[iw], cfg.lam_bridge)
            bridge_coef[c] = coef
            bridge[c] = math.expm1(float(_ridge_pred(np.array([[w1[c], w2[c]]]), xm, xs, coef, ym)[0]))
        # Stage (b): residual-space blend (Y - A) ~ (w1, w2) — ZERO target in design matrix!
        ok = has_ww & np.isfinite(A[idx])
        ib = idx[ok]
        if ib.size >= cfg.min_train and np.isfinite(A[c]) and np.isfinite(w1[c]) and np.isfinite(w2[c]):
            resid = Y[ib] - A[ib]
            X = np.column_stack([w1[ib], w2[ib]])
            xm, xs, coef, ym = _ridge(X, resid, cfg.lam_blend)
            blend_coef[c] = coef
            corr = float(np.clip(_ridge_pred(np.array([[w1[c], w2[c]]]), xm, xs, coef, ym)[0], -0.35, 0.35))
            corr_term[c] = corr
            blend[c] = math.expm1(max(0.0, float(A[c] + corr)))
    return {
        "bridge": bridge, "blend": blend, "corr_term": corr_term,
        "blend_coef": blend_coef, "bridge_coef": bridge_coef,
        "Y": Y, "A": A, "cl": cl, "ww_features": wwf, "targets": tgt,
    }


# ======================================================================================
# Dual-Bank Multi-Source Conformal Inference (MS-Conformal) & Comparators
# ======================================================================================
def _delta_bin(delta: int) -> int:
    """Map outage elapsed days delta >= 1 into 5 horizon bins {1-3, 4-7, 8-14, 15-24, 25+}."""
    if delta <= 3:
        return 0
    if delta <= 7:
        return 1
    if delta <= 14:
        return 2
    if delta <= 24:
        return 3
    return 4


_BIN_REP_DELTAS = (2, 5, 10, 18, 30)


def _clipped_quantile(buf: Sequence[float], alpha_t: float, floor_q: float = 0.04, ceil_q: float = 2.00) -> float:
    if len(buf) < 8:
        return 0.30
    lvl = float(np.clip(1.0 - alpha_t, 0.35, 0.999))
    q = float(np.quantile(np.asarray(buf, dtype=np.float64), lvl))
    return float(np.clip(max(q, floor_q), 0.02, ceil_q))


def _causal_pure_tail(y_final: np.ndarray, y_obs_h: np.ndarray, c: int, ult_buf: int = 80, roll_w: int = 90) -> float:
    """Strictly causal post-horizon tail factor: mean log((S_final+1)/(S_obs_H+1)) over t <= c - ult_buf."""
    hi = c - ult_buf + 1
    lo = max(6, hi - roll_w)
    if hi - lo < 15:
        return 0.0
    sf = np.zeros(hi - lo, dtype=np.float64)
    sh = np.zeros(hi - lo, dtype=np.float64)
    for idx, t in enumerate(range(lo, hi)):
        if np.any(~np.isfinite(y_final[t - 6 : t + 1])):
            sf[idx] = np.nan
        else:
            sf[idx] = float(np.sum(y_final[t - 6 : t + 1]))
        sh[idx] = float(np.sum(y_obs_h[t - 6 : t + 1]))
    ok = np.isfinite(sf) & np.isfinite(sh) & (sh >= 0.0)
    if int(ok.sum()) < 15:
        return 0.0
    r = np.log1p(np.maximum(sf[ok], 0.0)) - np.log1p(np.maximum(sh[ok], 0.0))
    return float(max(0.0, np.mean(r)))


def _causal_shrinkage_beta(
    Y_log: np.ndarray,
    w_log: np.ndarray,
    health_state: np.ndarray,
    c: int,
    H: int,
    win: int = 150,
    lam: float = 0.12,
    lag_step: int = 7,
) -> float:
    """Causal shrinkage wastewater log-elasticity ``beta_c in [0.0, 1.05]`` on healthy matured 7d changes."""
    hi = c - H
    lo = max(lag_step, hi - win)
    if hi - lo < 25:
        return 0.65
    dw_list, dy_list = [], []
    for t in range(lo, hi):
        tp = t - lag_step
        if health_state[t] == 0 and health_state[tp] == 0:
            if np.isfinite(Y_log[t]) and np.isfinite(Y_log[tp]) and np.isfinite(w_log[t]) and np.isfinite(w_log[tp]):
                dw_list.append(float(w_log[t] - w_log[tp]))
                dy_list.append(float(Y_log[t] - Y_log[tp]) / math.log(10.0))
    if len(dw_list) < 20:
        return 0.65
    dw = np.asarray(dw_list, dtype=np.float64)
    dy = np.asarray(dy_list, dtype=np.float64)
    dw_c = dw - dw.mean()
    dy_c = dy - dy.mean()
    denom = float(np.dot(dw_c, dw_c)) + lam
    beta = float(np.dot(dw_c, dy_c) / max(denom, 1e-9))
    return float(np.clip(beta, 0.0, 1.05))


def _smooth_ww_level_bridge(
    Y_log: np.ndarray,
    w1: np.ndarray,
    H: int = 21,
    win: int = 120,
    min_c: int = 60,
    lam: float = 1.0,
) -> np.ndarray:
    """Strictly causal 1-feature wastewater level bridge ``Y ~ w1`` (without volatile slope)."""
    n = Y_log.size
    br = np.full(n, np.nan, dtype=np.float64)
    for c in range(min_c, n):
        hi = c - H
        lo = max(min_c, hi - win)
        if hi - lo < 25 or not np.isfinite(w1[c]):
            continue
        idx = np.arange(lo, hi)
        ok = np.isfinite(Y_log[idx]) & np.isfinite(w1[idx])
        if int(ok.sum()) < 25:
            continue
        x = w1[idx[ok]]
        y = Y_log[idx[ok]]
        xm, ym = float(x.mean()), float(y.mean())
        xs = max(float(x.std()), 1e-6)
        xn = (x - xm) / xs
        b = float(np.dot(xn, y - ym)) / (float(np.dot(xn, xn)) + lam)
        pred = float(np.clip(ym + b * ((w1[c] - xm) / xs), 0.0, 14.0))
        br[c] = math.expm1(pred)
    return br


def run_dualbank_suite(
    triangle: Dict[str, np.ndarray],
    ww_log_asof: np.ndarray,
    cfg: Optional[ModuleAConfig] = None,
    alpha_target: float = 0.10,
    gamma: float = 0.03,
    use_pure_tail: bool = True,
    ult_buf: int = 80,
    oracle_mask: Optional[np.ndarray] = None,
    mon_cfg: Optional[MonitorConfig] = None,
    ww_beta: Optional[float] = None,
    monotone_arrivals: bool = True,
    update_bww_online: bool = True,
    ww_blend_weight: float = 0.75,
) -> Dict[str, object]:
    """
    Run Dual-Bank ``MS-Conformal`` and all 6 causal comparators (``CL-7d``, ``Emp-Roll(365)``,
    ``Freeze-Hold``, ``WW-Only``, ``WW-CL``, ``Oracle-Switch``) on a daily reporting triangle.

    All adaptive arms use strictly causal two-sided alpha-space ACI over empirical absolute
    log-residual banks, evaluate matured outcomes at the exact issued horizon bounds
    ``(lo_h[t], hi_h[t])`` uncontaminated by ``PureTail``, and settle every day regardless
    of future clinical state transitions. Set ``monotone_arrivals=False`` for signed-increment
    feeds with negative revisions to disable early upper-exceedance triggers cleanly.
    """
    cfg = cfg or ModuleAConfig()
    mon_cfg = mon_cfg or MonitorConfig()
    H = cfg.horizon
    arrivals = np.asarray(triangle["arrivals"], dtype=np.float64)
    dow = np.asarray(triangle["dow"], np.int64)
    n = arrivals.shape[0]

    cm = compute_causal_models(triangle, ww_log_asof, cfg)
    cl, blend, bridge = cm["cl"], cm["blend"], cm["bridge"]
    tgt = cm["targets"]
    S_obs = tgt["S_obs_h"]
    Y_obs_log = cm["Y"]  # log1p(max(S_obs_H, 0))
    w1_s = cm["ww_features"]["log_smooth"]

    tail_tr = np.zeros(n, dtype=np.float64)
    if use_pure_tail:
        for c in range(cfg.min_c, n):
            tail_tr[c] = _causal_pure_tail(tgt["y_final"], tgt["y_obs_h"], c, ult_buf=ult_buf, roll_w=90)

    mon_bridge = _smooth_ww_level_bridge(Y_obs_log, w1_s, H=H, win=cfg.train_win, min_c=cfg.min_c)
    z0 = np.zeros(n, dtype=np.int64)
    beta_prelim = np.full(n, 0.65 if ww_beta is None else float(ww_beta), dtype=np.float64)
    if ww_beta is None:
        for c in range(cfg.min_c, n):
            beta_prelim[c] = _causal_shrinkage_beta(Y_obs_log, w1_s, z0, c, H)
    health = monitor_clinical_channel(tgt, arrivals, dow, H, cfg=mon_cfg, cl_point=cl,
                                      ww_bridge=mon_bridge, ww_smooth=w1_s, beta_tr=beta_prelim)
    # On normal runs without explicit oracle_mask, Oracle-Switch uses all-healthy state (never copies false switches)
    oracle_st = np.asarray(oracle_mask, dtype=np.int64) if oracle_mask is not None else np.zeros(n, dtype=np.int64)

    # Pre-compute causal shrinkage elasticity trajectory beta_tr[c] strictly from past matured days
    beta_tr = np.full(n, 0.65 if ww_beta is None else float(ww_beta), dtype=np.float64)
    if ww_beta is None:
        for c in range(cfg.min_c, n):
            beta_tr[c] = _causal_shrinkage_beta(Y_obs_log, w1_s, health.state, c, H)

    def _ww_anchor_pred(c_now: int, c_anc: int, p_anc: float, beta_val: float) -> float:
        if not (np.isfinite(p_anc) and p_anc > 0 and np.isfinite(w1_s[c_now]) and np.isfinite(w1_s[c_anc])):
            return float(bridge[c_now]) if np.isfinite(bridge[c_now]) else float(p_anc)
        dw = float(np.clip(w1_s[c_now] - w1_s[c_anc], -1.2, 1.2))
        p_rel = float(p_anc) * (10.0 ** (beta_val * dw))
        if np.isfinite(bridge[c_now]) and bridge[c_now] > 0:
            w_b = float(np.clip(ww_blend_weight, 0.0, 1.0))
            return w_b * p_rel + (1.0 - w_b) * float(bridge[c_now])
        return p_rel

    arm_names = ("CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-Only", "WW-CL", "MS-Conformal", "Oracle-Switch")
    arms: Dict[str, ArmOutput] = {
        k: ArmOutput(
            name=k,
            point=np.full(n, np.nan), lo=np.full(n, np.nan), hi=np.full(n, np.nan),
            state=np.zeros(n, dtype=np.int64),
            extra={
                "bank_q": np.full(n, np.nan),
                "point_h": np.full(n, np.nan),
                "lo_h": np.full(n, np.nan),
                "hi_h": np.full(n, np.nan),
                "alpha_state": np.full(n, np.nan),
                "clip_slack": np.zeros(n, dtype=np.float64),
                "clip_slack_cl": np.zeros(n, dtype=np.float64),
                "clip_slack_ww": np.zeros(n, dtype=np.float64),
            },
        )
        for k in arm_names
    }

    # Alpha-space ACI states (correct sign: alpha <- alpha + gamma * (alpha_target - err))
    alpha_cl = float(alpha_target)
    alpha_wwcl = float(alpha_target)
    alpha_ms_cl = float(alpha_target)
    alpha_ms_ww = float(alpha_target)
    alpha_or_cl = float(alpha_target)
    alpha_or_ww = float(alpha_target)

    bank_cl_abs: List[float] = []
    bank_wwcl_abs: List[float] = []
    bank_ms_cl_abs: List[float] = []
    bank_ww_only: List[float] = []
    bank_ms_ww_bins: Dict[int, List[float]] = {b: [] for b in range(len(_BIN_REP_DELTAS))}
    bank_hold_bins: Dict[int, List[float]] = {b: [] for b in range(len(_BIN_REP_DELTAS))}
    bank_emproll: List[float] = []

    settled_ms = np.zeros(n, dtype=bool)
    outage_bin_hist = np.full(n, -1, dtype=np.int64)
    healthy_pt_hist = np.full(n, np.nan, dtype=np.float64)
    clean_pre_cusum_hist = np.full(n, np.nan, dtype=np.float64)

    last_healthy_pt_ms, last_healthy_c_ms = np.nan, -1
    last_healthy_pt_or, last_healthy_c_or = np.nan, -1
    last_healthy_pt_hd, last_healthy_c_hd = np.nan, -1
    outage_start_ms, outage_start_or, outage_start_hd = -1, -1, -1

    a_lo, a_hi = 0.005, 0.50

    for c in range(cfg.min_c, n):
        t = c - H
        floor = observable_partial_sum(tgt, c)
        tail_c = tail_tr[c]
        st_mon = int(health.state[c])
        st_ora = int(oracle_st[c])
        beta_c = float(beta_tr[c])

        # 1. Strictly causal updates at t = c - H (every day settles on its issuance bank!)
        if t >= cfg.min_c + 25 and np.isfinite(S_obs[t]):
            y_t_log = float(Y_obs_log[t])
            # CL-7d (strictly blind — zero health peek)
            if np.isfinite(arms["CL-7d"].extra["point_h"][t]):
                pt_c = arms["CL-7d"].extra["point_h"][t]
                bank_cl_abs.append(abs(y_t_log - math.log1p(pt_c)))
                if len(bank_cl_abs) > 180:
                    bank_cl_abs.pop(0)
                lo_t, hi_t = arms["CL-7d"].extra["lo_h"][t], arms["CL-7d"].extra["hi_h"][t]
                if np.isfinite(lo_t) and np.isfinite(hi_t):
                    err_c = 0.0 if (lo_t <= S_obs[t] <= hi_t) else 1.0
                    alpha_cl = float(np.clip(alpha_cl + gamma * (alpha_target - err_c), a_lo, a_hi))

            # WW-CL (strictly non-switching — zero health peek)
            if np.isfinite(arms["WW-CL"].extra["point_h"][t]):
                pt_wc = arms["WW-CL"].extra["point_h"][t]
                bank_wwcl_abs.append(abs(y_t_log - math.log1p(pt_wc)))
                if len(bank_wwcl_abs) > 180:
                    bank_wwcl_abs.pop(0)
                lo_t, hi_t = arms["WW-CL"].extra["lo_h"][t], arms["WW-CL"].extra["hi_h"][t]
                if np.isfinite(lo_t) and np.isfinite(hi_t):
                    err_wc = 0.0 if (lo_t <= S_obs[t] <= hi_t) else 1.0
                    alpha_wwcl = float(np.clip(alpha_wwcl + gamma * (alpha_target - err_wc), a_lo, a_hi))

            # WW-Only
            if np.isfinite(bridge[t]) and bridge[t] >= 0:
                bank_ww_only.append(abs(y_t_log - math.log1p(max(float(bridge[t]), 0.0))))
                if len(bank_ww_only) > 180:
                    bank_ww_only.pop(0)

            # MS-Conformal healthy residual bank + horizon-binned B_ww(bin) from healthy past pairs
            if health.state[t] == 0:
                if np.isfinite(arms["MS-Conformal"].extra["point_h"][t]):
                    bank_ms_cl_abs.append(abs(y_t_log - math.log1p(arms["MS-Conformal"].extra["point_h"][t])))
                    if len(bank_ms_cl_abs) > 180:
                        bank_ms_cl_abs.pop(0)
                for b_id, d_rep in enumerate(_BIN_REP_DELTAS):
                    t_anc = t - d_rep
                    if t_anc >= cfg.min_c and health.state[t_anc] == 0 and np.isfinite(blend[t_anc]) and blend[t_anc] > 0:
                        p_sim_ww = _ww_anchor_pred(t, t_anc, float(blend[t_anc]), float(beta_tr[t]))
                        if np.isfinite(p_sim_ww) and p_sim_ww > 0:
                            bank_ms_ww_bins[b_id].append(abs(y_t_log - math.log1p(p_sim_ww)))
                            if len(bank_ms_ww_bins[b_id]) > 180:
                                bank_ms_ww_bins[b_id].pop(0)
                        bank_hold_bins[b_id].append(abs(y_t_log - math.log1p(float(blend[t_anc]))))
                        if len(bank_hold_bins[b_id]) > 180:
                            bank_hold_bins[b_id].pop(0)

        # Outage bank settlement for ANY issued t >= cfg.min_c under health.state[t] != 0
        if t >= cfg.min_c and health.state[t] != 0 and (not settled_ms[t]) and np.isfinite(S_obs[t]):
            if update_bww_online and outage_bin_hist[t] >= 0 and np.isfinite(arms["MS-Conformal"].extra["point_h"][t]):
                b_t = int(outage_bin_hist[t])
                bank_ms_ww_bins[b_t].append(abs(float(Y_obs_log[t]) - math.log1p(arms["MS-Conformal"].extra["point_h"][t])))
                if len(bank_ms_ww_bins[b_t]) > 180:
                    bank_ms_ww_bins[b_t].pop(0)
            lo_t, hi_t = arms["MS-Conformal"].extra["lo_h"][t], arms["MS-Conformal"].extra["hi_h"][t]
            if np.isfinite(lo_t) and np.isfinite(hi_t):
                err_ww = 0.0 if (lo_t <= S_obs[t] <= hi_t) else 1.0
                raw_a = alpha_ms_ww + gamma * (alpha_target - err_ww)
                alpha_ms_ww = float(np.clip(raw_a, a_lo, a_hi))
                sl_ww = abs(alpha_ms_ww - raw_a)
                arms["MS-Conformal"].extra["clip_slack_ww"][c] += sl_ww
                arms["MS-Conformal"].extra["clip_slack"][c] += sl_ww
                settled_ms[t] = True

        # Oracle-Switch disjoint settlements
        if t >= cfg.min_c + 25 and np.isfinite(S_obs[t]):
            lo_o, hi_o = arms["Oracle-Switch"].extra["lo_h"][t], arms["Oracle-Switch"].extra["hi_h"][t]
            if np.isfinite(lo_o) and np.isfinite(hi_o):
                err_o = 0.0 if (lo_o <= S_obs[t] <= hi_o) else 1.0
                if oracle_st[t] == 0:
                    alpha_or_cl = float(np.clip(alpha_or_cl + gamma * (alpha_target - err_o), a_lo, a_hi))
                else:
                    alpha_or_ww = float(np.clip(alpha_or_ww + gamma * (alpha_target - err_o), a_lo, a_hi))

        # Populate Emp-Roll(365) strictly from t_ult = c - ult_buf matured finalized residuals
        t_ult = c - ult_buf
        if use_pure_tail and t_ult >= cfg.min_c + 6 and np.isfinite(cl[t_ult]) and cl[t_ult] > 0:
            if not np.any(~np.isfinite(tgt["y_final"][t_ult - 6 : t_ult + 1])):
                sf_ult = float(np.sum(tgt["y_final"][t_ult - 6 : t_ult + 1]))
                bank_emproll.append(math.log1p(max(sf_ult, 0.0)) - math.log1p(float(cl[t_ult])))
                if len(bank_emproll) > 365:
                    bank_emproll.pop(0)
        elif (not use_pure_tail) and t >= cfg.min_c and np.isfinite(cl[t]) and cl[t] > 0 and np.isfinite(S_obs[t]):
            bank_emproll.append(math.log1p(max(S_obs[t], 0.0)) - math.log1p(float(cl[t])))
            if len(bank_emproll) > 365:
                bank_emproll.pop(0)

        # Monotone early upper exceedance triggers + horizon-H settlement for healthy MS-Conformal B_cl
        # Always executes at c for healthy-issued t_p / t regardless of whether c is in outage!
        if monotone_arrivals:
            for k in range(1, min(H, c + 1)):
                t_p = c - k
                if t_p < cfg.min_c or settled_ms[t_p] or health.state[t_p] != 0:
                    continue
                hi_tp = arms["MS-Conformal"].extra["hi_h"][t_p]
                if np.isfinite(hi_tp):
                    p_tk = float(np.sum(np.array([tgt["cum"][t_p - u, min(u + k, H)] for u in range(7) if t_p >= u])))
                    if p_tk > hi_tp + 1e-9:
                        raw_a = alpha_ms_cl + gamma * (alpha_target - 1.0)
                        alpha_ms_cl = float(np.clip(raw_a, a_lo, a_hi))
                        sl_cl = abs(alpha_ms_cl - raw_a)
                        arms["MS-Conformal"].extra["clip_slack_cl"][c] += sl_cl
                        arms["MS-Conformal"].extra["clip_slack"][c] += sl_cl
                        settled_ms[t_p] = True
        if t >= cfg.min_c and (not settled_ms[t]) and health.state[t] == 0 and np.isfinite(S_obs[t]):
            lo_t, hi_t = arms["MS-Conformal"].extra["lo_h"][t], arms["MS-Conformal"].extra["hi_h"][t]
            if np.isfinite(lo_t) and np.isfinite(hi_t):
                err_ms = 0.0 if (lo_t <= S_obs[t] <= hi_t) else 1.0
                raw_a = alpha_ms_cl + gamma * (alpha_target - err_ms)
                alpha_ms_cl = float(np.clip(raw_a, a_lo, a_hi))
                sl_cl = abs(alpha_ms_cl - raw_a)
                arms["MS-Conformal"].extra["clip_slack_cl"][c] += sl_cl
                arms["MS-Conformal"].extra["clip_slack"][c] += sl_cl
                settled_ms[t] = True

        # --- Helper to emit horizon-H + symmetrically tail-adjusted bounds ---
        def _emit(arm_key: str, p_raw: float, q_rad: float, st_val: int, a_val: float) -> None:
            p_h = max(float(p_raw), floor)
            lo_h = math.expm1(max(0.0, math.log1p(p_h) - q_rad))
            hi_h = max(math.expm1(math.log1p(p_h) + q_rad), p_h)
            arms[arm_key].extra["point_h"][c] = p_h
            arms[arm_key].extra["lo_h"][c] = lo_h
            arms[arm_key].extra["hi_h"][c] = hi_h
            arms[arm_key].extra["bank_q"][c] = q_rad
            arms[arm_key].extra["alpha_state"][c] = a_val
            arms[arm_key].point[c] = math.expm1(max(0.0, math.log1p(p_h) + tail_c))
            arms[arm_key].lo[c] = max(math.expm1(max(0.0, math.log1p(p_h) - q_rad + tail_c)), floor)
            arms[arm_key].hi[c] = max(math.expm1(max(0.0, math.log1p(p_h) + q_rad + tail_c)), arms[arm_key].point[c])
            arms[arm_key].state[c] = st_val

        # A. CL-7d (blind clinical two-sided alpha-ACI)
        if np.isfinite(cl[c]):
            q_c = _clipped_quantile(bank_cl_abs, alpha_cl, floor_q=0.04)
            _emit("CL-7d", cl[c], q_c, 0, alpha_cl)

        # B. Emp-Roll(365)
        if np.isfinite(cl[c]):
            p = max(float(cl[c]), floor)
            q_er_hi = float(np.clip(max(float(np.quantile(bank_emproll, 1.0 - alpha_target / 2.0)), 0.04), 0.02, 2.00)) if len(bank_emproll) >= 20 else 0.25
            q_er_lo = float(np.clip(max(float(-np.quantile(bank_emproll, alpha_target / 2.0)), 0.02), 0.02, 2.00)) if len(bank_emproll) >= 20 else 0.25
            arms["Emp-Roll(365)"].point[c] = p
            arms["Emp-Roll(365)"].lo[c] = max(math.expm1(max(0.0, math.log1p(p) - q_er_lo)), floor)
            arms["Emp-Roll(365)"].hi[c] = max(math.expm1(math.log1p(p) + q_er_hi), p)

        # C. WW-Only
        if np.isfinite(bridge[c]):
            q_wo = _clipped_quantile(bank_ww_only, alpha_target, floor_q=0.05)
            _emit("WW-Only", bridge[c], q_wo, 0, alpha_target)

        # D. WW-CL (non-switching residual blend)
        if np.isfinite(blend[c]):
            q_wc = _clipped_quantile(bank_wwcl_abs, alpha_wwcl, floor_q=0.04)
            _emit("WW-CL", blend[c], q_wc, 0, alpha_wwcl)

        # E. Freeze-Hold (monitored flat carry-forward)
        if st_mon == 0:
            p_hd = blend[c] if np.isfinite(blend[c]) else cl[c]
            if np.isfinite(p_hd):
                last_healthy_pt_hd, last_healthy_c_hd = float(p_hd), c
            outage_start_hd = -1
            q_hd = _clipped_quantile(bank_ms_cl_abs if len(bank_ms_cl_abs) >= 8 else bank_wwcl_abs, alpha_target)
        else:
            if outage_start_hd < 0:
                outage_start_hd = c
            anc_c_hd = last_healthy_c_hd
            anc_p_hd = last_healthy_pt_hd
            if st_mon == 1:
                ok_cln = np.where(np.isfinite(clean_pre_cusum_hist[:outage_start_hd]))[0]
                if ok_cln.size > 0:
                    anc_c_hd = int(ok_cln[-1])
                    anc_p_hd = float(clean_pre_cusum_hist[anc_c_hd])
            elif st_mon == 2:
                c_pre = max(cfg.min_c, outage_start_hd - mon_cfg.asc_persist - 4)
                ok_pre = np.where(np.isfinite(healthy_pt_hist[: c_pre + 1]))[0]
                if ok_pre.size > 0:
                    anc_c_hd = int(ok_pre[-1])
                    anc_p_hd = float(healthy_pt_hist[anc_c_hd])
            delta_hd = max(1, c - anc_c_hd) if anc_c_hd >= 0 else 5
            p_hd = anc_p_hd if np.isfinite(anc_p_hd) else (blend[c] if np.isfinite(blend[c]) else cl[c])
            q_hd = _clipped_quantile(bank_hold_bins[_delta_bin(delta_hd)], alpha_target, floor_q=0.08)
        if np.isfinite(p_hd):
            _emit("Freeze-Hold", p_hd, q_hd, st_mon, alpha_target)

        # F. MS-Conformal (Dual-Bank Regime-Switched + Shrinkage Wastewater Anchor Bridge)
        if st_mon == 0:
            p_ms = blend[c] if np.isfinite(blend[c]) else cl[c]
            if np.isfinite(p_ms):
                last_healthy_pt_ms, last_healthy_c_ms = float(p_ms), c
                healthy_pt_hist[c] = float(p_ms)
                if health.freeze_cusum[c] == 0.0:
                    clean_pre_cusum_hist[c] = float(p_ms)
            outage_start_ms = -1
            q_ms = _clipped_quantile(bank_ms_cl_abs, alpha_ms_cl, floor_q=0.04)
            a_ms = alpha_ms_cl
        else:
            if outage_start_ms < 0:
                outage_start_ms = c
            anc_c_ms = last_healthy_c_ms
            anc_p_ms = last_healthy_pt_ms
            if st_mon == 1:
                # Roll anchor strictly back to last clean pre-CUSUM day (freeze_cusum == 0)
                ok_cln = np.where(np.isfinite(clean_pre_cusum_hist[:outage_start_ms]))[0]
                if ok_cln.size > 0:
                    anc_c_ms = int(ok_cln[-1])
                    anc_p_ms = float(clean_pre_cusum_hist[anc_c_ms])
            elif st_mon == 2:
                # Roll anchor strictly back prior to gradual ascertainment drop persistence window
                c_pre = max(cfg.min_c, outage_start_ms - mon_cfg.asc_persist - 4)
                ok_pre = np.where(np.isfinite(healthy_pt_hist[: c_pre + 1]))[0]
                if ok_pre.size > 0:
                    anc_c_ms = int(ok_pre[-1])
                    anc_p_ms = float(healthy_pt_hist[anc_c_ms])
            delta_ms = max(1, c - anc_c_ms) if anc_c_ms >= 0 else 5
            b_ms = _delta_bin(delta_ms)
            outage_bin_hist[c] = b_ms
            p_ms = _ww_anchor_pred(c, anc_c_ms, anc_p_ms, beta_c) if anc_c_ms >= 0 else bridge[c]
            q_ms = _clipped_quantile(bank_ms_ww_bins[b_ms], alpha_ms_ww, floor_q=0.08)
            a_ms = alpha_ms_ww
        if np.isfinite(p_ms):
            _emit("MS-Conformal", p_ms, q_ms, st_mon, a_ms)

        # G. Oracle-Switch (independent Dual-Bank governors on exact oracle outage mask)
        if st_ora == 0:
            p_or = blend[c] if np.isfinite(blend[c]) else cl[c]
            if np.isfinite(p_or):
                last_healthy_pt_or, last_healthy_c_or = float(p_or), c
            outage_start_or = -1
            q_or = _clipped_quantile(bank_ms_cl_abs if len(bank_ms_cl_abs) >= 8 else bank_wwcl_abs, alpha_or_cl, floor_q=0.04)
            a_or = alpha_or_cl
        else:
            if outage_start_or < 0:
                outage_start_or = c
            delta_or = max(1, c - last_healthy_c_or) if last_healthy_c_or >= 0 else 5
            p_or = _ww_anchor_pred(c, last_healthy_c_or, last_healthy_pt_or, beta_c) if last_healthy_c_or >= 0 else bridge[c]
            q_or = _clipped_quantile(bank_ms_ww_bins[_delta_bin(delta_or)], alpha_or_ww, floor_q=0.08)
            a_or = alpha_or_ww
        if np.isfinite(p_or):
            _emit("Oracle-Switch", p_or, q_or, st_ora, a_or)

    return {
        "arms": arms,
        "targets": tgt,
        "health": health,
        "tail_tr": tail_tr,
        "beta_tr": beta_tr,
        "cl_point": cl,
        "ww_bridge": bridge,
        "ww_blend": blend,
    }


# ======================================================================================
# External Weekly Suite (US CDC NWSS + NHSN & Multi-Pathogen 4w Freeze Replication)
# ======================================================================================
def run_weekly_multisource_outage_suite(
    clin_weekly: np.ndarray,
    ww_log10_weekly: np.ndarray,
    outage_starts: Sequence[int],
    outage_len_weeks: int = 3,
    mode: str = "freeze",  # "freeze" (0 observed clinical reports in [S, S+L)) | "drop50" (0.5x observed)
    alpha: float = 0.10,
    pub_lag_weeks: int = 1,
    ww_beta: Optional[float] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Strictly causal weekly multi-source evaluation under reporting freezes or ascertainment drops:
      * Masks clinical input ``y_obs`` FIRST over ``[S, S + L)`` (so NO predictor can read
        unperturbed ``y_true`` inside the outage window).
      * Applies ``pub_lag_weeks`` wastewater publication lag (default ``1`` week).
      * ``MS-Conformal`` runs a causal weekly channel monitor (freeze vs. 2-week standardized
        WW-vs-clinical discrepancy) distinguishing it cleanly from ``Oracle-Switch``.
      * Uses causal shrinkage wastewater elasticity ``beta_w in [0.0, 1.05]``.
    """
    y_true = np.asarray(clin_weekly, dtype=np.float64)
    w_raw = np.asarray(ww_log10_weekly, dtype=np.float64)
    W = y_true.size
    # Causal 1w (or pub_lag_weeks) shifted availability + 2-week smoothing
    w_avail = np.full(W, np.nan, dtype=np.float64)
    if pub_lag_weeks <= 0:
        w_avail[:] = w_raw
    elif pub_lag_weeks < W:
        w_avail[pub_lag_weeks:] = w_raw[:-pub_lag_weeks]
    w_sm = F.trailing_mean(w_avail, 2)

    agg = {k: {"sq": [], "cov": [], "pb": [], "pb_log": [], "lre": [], "cid": []} for k in ("CL-Hold", "WW-Only", "MS-Conformal", "Oracle-Switch")}
    betas_used: List[float] = []
    det_hits = 0
    total_eps = 0

    def _ww_only_pred_obs(idx_now: int, y_obs: np.ndarray, max_train_idx: Optional[int] = None) -> float:
        hi_i = idx_now - 1 if max_train_idx is None else min(idx_now - 1, max_train_idx)
        lo_i = max(0, hi_i - 52)
        if hi_i <= lo_i or not np.isfinite(w_sm[idx_now]):
            return float("nan")
        sub_y, sub_w = y_obs[lo_i:hi_i], w_sm[lo_i:hi_i]
        ok = np.isfinite(sub_y) & (sub_y > 0) & np.isfinite(sub_w)
        if int(ok.sum()) < 15:
            return float("nan")
        X = np.column_stack([np.ones(int(ok.sum())), sub_w[ok]])
        yt = np.log1p(sub_y[ok])
        coef = np.linalg.lstsq(X, yt, rcond=None)[0]
        return float(max(math.expm1(float(coef[0] + coef[1] * w_sm[idx_now])), 0.0))

    def _weekly_shrinkage_beta(idx_cut: int, y_obs: np.ndarray) -> float:
        if ww_beta is not None:
            return float(ww_beta)
        lo_i = max(2, idx_cut - 52)
        dw_l, dy_l = [], []
        for t in range(lo_i, idx_cut):
            if np.isfinite(y_obs[t]) and y_obs[t] > 0 and np.isfinite(y_obs[t - 2]) and y_obs[t - 2] > 0:
                if np.isfinite(w_sm[t]) and np.isfinite(w_sm[t - 2]):
                    dw_l.append(float(w_sm[t] - w_sm[t - 2]))
                    dy_l.append(float(math.log1p(y_obs[t]) - math.log1p(y_obs[t - 2])) / math.log(10.0))
        if len(dw_l) < 15:
            return 0.65
        dw = np.asarray(dw_l, dtype=np.float64)
        dy = np.asarray(dy_l, dtype=np.float64)
        dw_c, dy_c = dw - dw.mean(), dy - dy.mean()
        return float(np.clip(float(np.dot(dw_c, dy_c)) / (float(np.dot(dw_c, dw_c)) + 0.08), 0.0, 1.05))

    for S in sorted(int(s) for s in outage_starts):
        if S < 60 or S + outage_len_weeks >= W:
            continue
        if not np.isfinite(y_true[S - 1]):
            continue
        total_eps += 1

        # Build degraded observed clinical series for this outage episode (no arm touches y_true[S:S+L])
        y_obs = y_true.copy()
        if mode == "freeze":
            y_obs[S : S + outage_len_weeks] = 0.0
        elif mode == "drop50":
            y_obs[S : S + outage_len_weeks] = 0.5 * y_true[S : S + outage_len_weeks]
        else:
            raise ValueError(f"Unsupported weekly outage mode: {mode}")

        beta_S = _weekly_shrinkage_beta(S, y_obs)
        betas_used.append(beta_S)

        ww_bank: Dict[int, List[float]] = {d: [] for d in range(1, outage_len_weeks + 1)}
        ww_only_res: List[float] = []
        disc_hist: List[float] = []
        for t in range(55, S):
            if not (np.isfinite(y_obs[t]) and y_obs[t] > 0):
                continue
            po = _ww_only_pred_obs(t, y_obs)
            if np.isfinite(po) and po > 0:
                ww_only_res.append(abs(math.log1p(y_obs[t]) - math.log1p(po)))
                disc_hist.append(math.log1p(y_obs[t]) - math.log1p(po))
            for d in range(1, outage_len_weeks + 1):
                t_a = t - d
                if t_a >= 0 and np.isfinite(y_obs[t_a]) and y_obs[t_a] > 0 and np.isfinite(w_sm[t]) and np.isfinite(w_sm[t_a]):
                    p_anc = float(y_obs[t_a]) * (10.0 ** (beta_S * float(np.clip(w_sm[t] - w_sm[t_a], -1.0, 1.0))))
                    ww_bank[d].append(abs(math.log1p(y_obs[t]) - math.log1p(p_anc)))

        # Weekly healthy residual bank for unswitched MS-Conformal weeks (before detection)
        q_ww_o = float(np.quantile(ww_only_res[-104:], 1.0 - alpha)) if len(ww_only_res) >= 12 else 0.45
        q_hl = float(np.quantile(np.abs(disc_hist[-52:]), 1.0 - alpha)) if len(disc_hist) >= 12 else 0.30
        base_disc = np.asarray(disc_hist[-26:], dtype=np.float64)
        med_d = float(np.median(base_disc)) if base_disc.size >= 8 else 0.0
        mad_d = max(1.4826 * float(np.median(np.abs(base_disc - med_d))), 0.12) if base_disc.size >= 8 else 0.25

        # Causal weekly clinical monitor state across d = 1..L (zero reference to S!)
        y_anc_ora = float(y_obs[S - 1])
        w_anc_ora = float(w_sm[S - 1])
        last_pos_idx = S - 1
        last_pos_y = y_anc_ora
        sw_mode = 0
        asc_streak = 0
        ep_detected = False
        anc_idx_ms = S - 1
        y_anc_ms = y_anc_ora

        for d in range(1, outage_len_weeks + 1):
            w_idx = S + d - 1
            yt = float(y_true[w_idx])
            yo = float(y_obs[w_idx])
            if not (np.isfinite(yt) and yt >= 0):
                continue

            # WW-Only (trains strictly on positive observed y_obs prior to w_idx; zero outage leakage)
            p_wo = _ww_only_pred_obs(w_idx, y_obs)
            if not np.isfinite(p_wo):
                p_wo = last_pos_y
            lo_wo = math.expm1(max(0.0, math.log1p(p_wo) - q_ww_o))
            hi_wo = math.expm1(math.log1p(p_wo) + q_ww_o)

            # 1. CL-Hold (holds last reported positive count when frozen; outputs degraded yo under drop50)
            p_hd = last_pos_y if (yo <= 0.15 * last_pos_y) else yo
            hd_res = [abs(math.log1p(y_obs[k]) - math.log1p(y_obs[k - d])) for k in range(max(55, d), w_idx)
                      if np.isfinite(y_obs[k]) and np.isfinite(y_obs[k - d]) and y_obs[k - d] > 0 and y_obs[k] > 0]
            q_hd = float(np.quantile(hd_res[-104:], 1.0 - alpha)) if len(hd_res) >= 12 else 0.40
            lo_hd = math.expm1(max(0.0, math.log1p(p_hd) - q_hd))
            hi_hd = math.expm1(math.log1p(p_hd) + q_hd)

            # 2. Update causal weekly monitor on yo (uses 4w lagged clinical training window — zero oracle S!)
            if sw_mode == 0:
                ref_pos = [y_obs[k] for k in range(max(0, w_idx - 8), w_idx) if np.isfinite(y_obs[k]) and y_obs[k] > 0]
                ref_med = float(np.median(ref_pos)) if ref_pos else last_pos_y
                if yo <= 0.15 * ref_med:
                    sw_mode = 1
                    anc_idx_ms = last_pos_idx
                    y_anc_ms = last_pos_y
                    ep_detected = True
                else:
                    po_clean = _ww_only_pred_obs(w_idx, y_obs, max_train_idx=max(0, w_idx - 4))
                    sharp_hit = False
                    if np.isfinite(po_clean) and po_clean > 0 and np.isfinite(yo) and yo > 0:
                        d_now = math.log1p(yo) - math.log1p(po_clean)
                        sh = d_now - med_d
                        zv = sh / mad_d
                        if sh < -0.40 and zv < -1.5:
                            asc_streak += 1
                        else:
                            asc_streak = 0
                        if sh < -0.60 and zv < -2.0:
                            sharp_hit = True
                    if asc_streak >= 2 or sharp_hit:
                        sw_mode = 2
                        back = 2 if asc_streak >= 2 else 1
                        anc_idx_ms = max(0, w_idx - back)
                        y_anc_ms = float(y_obs[anc_idx_ms]) if np.isfinite(y_obs[anc_idx_ms]) and y_obs[anc_idx_ms] > 0 else last_pos_y
                        ep_detected = True
                    elif np.isfinite(yo) and yo > 0:
                        last_pos_idx = w_idx
                        last_pos_y = float(yo)

            # 3. MS-Conformal (causal monitor)
            if sw_mode == 0:
                p_ms = yo
                q_ms = q_hl
            else:
                d_elapsed = max(1, min(w_idx - anc_idx_ms, outage_len_weeks))
                w_anc_ms = float(w_sm[anc_idx_ms])
                if np.isfinite(w_sm[w_idx]) and np.isfinite(w_anc_ms):
                    p_ms = y_anc_ms * (10.0 ** (beta_S * float(np.clip(w_sm[w_idx] - w_anc_ms, -1.0, 1.0))))
                else:
                    p_ms = p_wo
                q_ms = float(np.quantile(ww_bank[d_elapsed][-104:], 1.0 - alpha)) if len(ww_bank[d_elapsed]) >= 12 else 0.40
            lo_ms = math.expm1(max(0.0, math.log1p(p_ms) - q_ms))
            hi_ms = math.expm1(math.log1p(p_ms) + q_ms)

            # 4. Oracle-Switch (exact onset S)
            if np.isfinite(w_sm[w_idx]) and np.isfinite(w_anc_ora):
                p_or = y_anc_ora * (10.0 ** (beta_S * float(np.clip(w_sm[w_idx] - w_anc_ora, -1.0, 1.0))))
            else:
                p_or = p_wo
            q_or = float(np.quantile(ww_bank[d][-104:], 1.0 - alpha)) if len(ww_bank[d]) >= 12 else 0.40
            lo_or = math.expm1(max(0.0, math.log1p(p_or) - q_or))
            hi_or = math.expm1(math.log1p(p_or) + q_or)

            for name, p, lo, hi in [
                ("CL-Hold", p_hd, lo_hd, hi_hd),
                ("WW-Only", p_wo, lo_wo, hi_wo),
                ("MS-Conformal", p_ms, lo_ms, hi_ms),
                ("Oracle-Switch", p_or, lo_or, hi_or),
            ]:
                agg[name]["sq"].append((p - yt) ** 2)
                agg[name]["cov"].append(1.0 if (lo <= yt <= hi) else 0.0)
                df_95 = yt - hi
                agg[name]["pb"].append(float(max(0.95 * df_95, -0.05 * df_95)))
                df_l95 = math.log1p(yt) - math.log1p(max(hi, 0.0))
                agg[name]["pb_log"].append(float(max(0.95 * df_l95, -0.05 * df_l95)))
                agg[name]["lre"].append(abs(math.log1p(p) - math.log1p(yt)))
                agg[name]["cid"].append(int(S))
        if ep_detected:
            det_hits += 1

    res = {
        k: {
            "rmse": float(np.sqrt(np.mean(v["sq"]))) if v["sq"] else 0.0,
            "coverage_90": float(np.mean(v["cov"])) if v["cov"] else 0.0,
            "pinball_95": float(np.mean(v["pb"])) if v["pb"] else 0.0,
            "log_ratio_err": float(np.mean(v["lre"])) if v["lre"] else 0.0,
            "n": int(len(v["cov"])),
        }
        for k, v in agg.items()
    }
    res["_meta"] = {
        "mean_beta_hat": float(np.mean(betas_used)) if betas_used else 0.65,
        "detection_rate": float(det_hits / max(total_eps, 1)),
        "n_episodes": int(total_eps),
    }
    res["_episode_data"] = {
        k: {"pb_log": list(v["pb_log"]), "lre": list(v["lre"]), "cid": list(v["cid"])}
        for k, v in agg.items()
    }
    return res


# ======================================================================================
# Strictly causal multi-pathogen standardized increment & descriptive wave helpers
# ======================================================================================
def causal_standardized_increment(x: np.ndarray, smooth: int, scale_win: int, floor: float = 1e-3) -> np.ndarray:
    """Causally standardized increment ``z[i] = (s[i] - s[i-1]) / sigma[i]`` using past ``scale_win`` MAD."""
    x = np.asarray(x, np.float64)
    s = F.trailing_mean(x, smooth)
    g = np.full(x.size, np.nan)
    g[1:] = s[1:] - s[:-1]
    sig = np.full(x.size, np.nan)
    for i in range(x.size):
        seg = g[max(1, i - scale_win) : i]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 8:
            sig[i] = max(1.4826 * float(np.median(np.abs(seg - np.median(seg)))), floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = g / sig
    return np.clip(z, -4.0, 4.0)


def residual_cusum(z: np.ndarray, k: float = 0.5, clip_z: float = 4.0) -> np.ndarray:
    """One-sided causal CUSUM ``S[i] = max(0, S[i-1] + clip(z[i]) - k)``."""
    z = np.asarray(z, np.float64)
    S = np.zeros(z.size, np.float64)
    for i in range(1, z.size):
        zi = z[i]
        S[i] = max(0.0, S[i - 1] + float(np.clip(zi, -clip_z, clip_z)) - k) if np.isfinite(zi) else S[i - 1]
    return S


def _fill_for_labelling(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, np.float64).copy()
    ok = np.isfinite(v)
    if ok.all() or not ok.any():
        return v
    idx = np.arange(v.size)
    v[~ok] = np.interp(idx[~ok], idx[ok], v[ok])
    return v


@dataclass
class Wave:
    onset: int
    peak: int


def label_waves(level_log10: np.ndarray, smooth: int = 3, rise_thresh: float = 0.30,
                min_len: int = 3, lookahead: int = 16) -> List[Wave]:
    """RETROSPECTIVE descriptive wave counter on a complete series (never consulted by models)."""
    s = F.trailing_mean(_fill_for_labelling(level_log10), smooth)
    n = s.size
    cand: List[Wave] = []
    for i in range(n):
        lo, hi = max(0, i - min_len), min(n - 1, i + min_len)
        if not np.isfinite(s[i]) or s[i] > np.nanmin(s[lo : hi + 1]) + 1e-9:
            continue
        end = min(n, i + lookahead + 1)
        seg = s[i:end]
        ok = np.isfinite(seg)
        if ok.sum() < 3:
            continue
        j = int(np.nanargmax(np.where(ok, seg, -np.inf)))
        if j >= 1 and seg[j] - s[i] >= rise_thresh:
            cand.append(Wave(onset=i, peak=i + j))
    cand.sort(key=lambda w: w.onset)
    merged: List[Wave] = []
    for w in cand:
        if merged and w.onset <= merged[-1].peak:
            merged[-1] = Wave(merged[-1].onset, max(merged[-1].peak, w.peak))
        else:
            merged.append(w)
    return merged
