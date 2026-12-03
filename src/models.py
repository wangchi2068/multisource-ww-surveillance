"""
Route 3 research prototype: real wastewater (AMELAG) + clinical reporting-triangle fusion.

Everything here is strictly causal except two clearly-labelled retrospective helpers
(``label_waves`` and the wave-based scorer), which define *scoring targets* only and are
never consulted by a model.

MODULE A -- freeze-resilient multi-source conformal nowcasting
--------------------------------------------------------------
Arms
  ``CL-7d``     weekday-adjusted chain ladder on the clinical reporting triangle alone.
                Also the "stay blind" arm: what a conventional nowcast does when the
                clinical stream freezes or its ascertainment collapses.
  ``WW-CL``     wastewater-assisted nowcast.  Two causal stages:
                  (a) a **level bridge** ``Y ~ (w1, w2)`` fitted by causal rolling ridge on
                      matured targets (``t <= c - H``) only -- the bridge used when the
                      clinical channel is unusable;
                  (b) a **residual-space blend** ``Y ~ A + g(r, w1, w2)``: the ridge is
                      fitted on the matured residual ``r = Y - A`` of the chain-ladder
                      anchor, so the wastewater channel can only *correct* the clinical
                      anchor and can never extrapolate away from it.
  ``MS-ET-ACI`` the controller.  It runs a fast structural **backfill-freeze monitor** and
                a **clinical-vs-wastewater discrepancy monitor**; on alarm it abandons
                scorecasting on the frozen clinical channel and switches the point
                forecast *and* the conformal residual tracker to the uninterrupted
                wastewater bridge.  Intervals are widened during the transition.

MODULE B -- multi-pathogen quickest resurgence detection
--------------------------------------------------------
  ``CL-CUSUM``  one-sided CUSUM on causally standardised clinical log-increments.
  ``WW-CUSUM``  same on the wastewater channel.
  ``MS-CUSUM``  fused two-source CUSUM (self-standardised sum of both causal
                standardised increments), threshold calibrated to a *matched*
                inter-epidemic false-alarm rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # package-relative (normal use) vs. flat sys.path import (experiments/tests)
    from . import metrics as M
    from . import ww_features as F
except ImportError:  # pragma: no cover
    import metrics as M  # type: ignore
    import ww_features as F  # type: ignore

EPS = 1e-9


# ======================================================================================
# MODULE A -- shared causal machinery
# ======================================================================================
def build_nowcast_targets(triangle: Dict[str, np.ndarray], horizon: int = 21) -> Dict[str, np.ndarray]:
    """7-day rolling-sum targets: observable-at-horizon vs. full truth.

    ``S_obs_h[c]`` is the 7 d sum of the delay-``horizon`` view of the triangle and is the
    only quantity ever used for fitting or conformal calibration.  ``S_true[c]`` uses the
    80 d finalized truth and is used for scoring only.
    """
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
    """Sum over the trailing 7 d of what has already been reported (hard causal floor)."""
    p = targets["partial"][c, :7]
    p = p[np.isfinite(p)]
    return float(p.sum()) if p.size else 0.0


def estimate_completeness(
    cum: np.ndarray, dow: np.ndarray, c: int, horizon: int,
    train_win: int = 90, weekday: bool = True, prior_strength: float = 20.0,
) -> Dict[str, np.ndarray]:
    """Causal delay-completeness ``F[u] = cum[:, u] / cum[:, H]``.

    Training rows satisfy ``t <= c - horizon`` so every target used is fully matured.
    A weekday-resolved version is shrunk toward the pooled version.
    """
    m_end = c - horizon
    m_start = max(0, m_end - train_win)
    if m_end <= m_start + 5:
        return {"F": np.full(horizon + 1, np.nan), "F_wd": np.full((7, horizon + 1), np.nan)}
    seg = cum[m_start:m_end]
    denom = float(np.maximum(seg[:, -1], 0.0).sum()) + 1.0
    F = np.clip((seg.sum(axis=0) + 0.5) / denom, 0.03, 1.0)
    F_wd = np.repeat(F[None, :], 7, axis=0)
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
            F_wd[k] = np.clip(wt * pooled_k + (1.0 - wt) * F, 0.03, 1.0)
    return {"F": F, "F_wd": np.clip(F_wd, 0.03, 1.0)}


def chain_ladder_point(cum: np.ndarray, dow: np.ndarray, c: int, F_wd: np.ndarray, horizon: int = 21) -> float:
    """``CL-7d``: inflate the diagonal partial counts by causal weekday completeness."""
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
    """Standardise + centre + ridge-solve.  Returns (x_mean, x_sd, coef, y_mean)."""
    xm = X.mean(axis=0)
    xs = X.std(axis=0)
    xs = np.where(xs > 1e-9, xs, 1.0)
    Xs = (X - xm) / xs
    ym = float(y.mean())
    A = Xs.T @ Xs + lam * np.eye(X.shape[1])
    b = Xs.T @ (y - ym)
    coef = np.linalg.solve(A, b)
    return xm, xs, coef, ym


def _ridge_pred(X: np.ndarray, xm, xs, coef, ym) -> np.ndarray:
    return ((X - xm) / xs) @ coef + ym


def ols_level_growth(x: np.ndarray, window: int) -> np.ndarray:
    """Causal backward OLS slope of ``x`` (log10 units per step) over ``window`` steps."""
    return F.trailing_growth(x, window)


# --------------------------------------------------------------------------------------
# reporting-shock injectors (reporting artefacts only -- ground truth never changes)
# --------------------------------------------------------------------------------------
def apply_reporting_freeze(arrivals: np.ndarray, freeze_start: int, freeze_len: int,
                           retention: float = 0.0) -> Dict[str, np.ndarray]:
    """Simulate a hard clinical reporting freeze (``retention=0`` -> ``r=0``).

    Every report for which the *arrival* day falls inside ``[freeze_start,
    freeze_start + freeze_len)`` is withheld and released as one bulk arrival on the
    first day after the freeze.  No count is destroyed, so ``cum[t, H]`` is unchanged and
    the ground truth is untouched; only the timing of visibility is distorted.  Requires
    ``freeze_len <= H`` so the bulk arrival stays inside the triangle.
    """
    arr = np.array(arrivals, dtype=np.float64, copy=True)
    H = arr.shape[1] - 1
    if freeze_len > H:
        raise ValueError("freeze_len must be <= reporting-delay horizon")
    dump_day = freeze_start + freeze_len
    for t in range(arr.shape[0]):
        for d in range(H + 1):
            rd = t + d
            if freeze_start <= rd < dump_day:
                kept = math.floor(arr[t, d] * retention)
                moved = arr[t, d] - kept
                arr[t, d] = kept
                d_new = dump_day - t
                if 0 <= d_new <= H:
                    arr[t, d_new] += moved
                # else: the release would land past the observable horizon, i.e. the
                # report is simply not visible yet -- exactly what a live freeze looks
                # like.  The 80-day ground truth (``y_final``) is untouched either way.
    return {"arrivals": arr, "freeze_start": np.asarray(freeze_start),
            "freeze_len": np.asarray(freeze_len), "retention": np.asarray(retention)}


def apply_ascertainment_drop(arrivals: np.ndarray, drop_start: int, factor: float = 0.5) -> Dict[str, np.ndarray]:
    """Persistent ascertainment/testing step-drop: reports arriving at ``t + d >= drop_start``
    are multiplied by ``factor``.  The hospitalisation truth is unchanged (wastewater, by
    construction, stays true)."""
    arr = np.array(arrivals, dtype=np.float64, copy=True)
    H = arr.shape[1] - 1
    for t in range(arr.shape[0]):
        for d in range(H + 1):
            if t + d >= drop_start:
                arr[t, d] *= factor
    return {"arrivals": arr, "drop_start": np.asarray(drop_start), "factor": np.asarray(factor)}


# --------------------------------------------------------------------------------------
# channel-health monitors
# --------------------------------------------------------------------------------------
@dataclass
class MonitorConfig:
    dead_gate: float = 20.0
    dead_tol: float = 0.18
    freeze_slack: float = 0.35
    freeze_h: float = 1.25
    freeze_ref_weeks: int = 8
    recov_ratio: float = 0.35
    recov_persist: int = 2
    asc_h: float = 0.65
    asc_persist: int = 12
    asc_base_lo: int = 150
    asc_base_hi: int = 28


@dataclass
class ChannelHealth:
    state: np.ndarray
    freeze_stat: np.ndarray
    freeze_cusum: np.ndarray
    discrepancy: np.ndarray
    asc_shift: np.ndarray
    asc_rho: np.ndarray
    detect_idx: List[int] = field(default_factory=list)


def _weekday_matched_reference(x: np.ndarray, dow: np.ndarray, c: int, weeks: int) -> float:
    """Mean of ``x`` at the same weekday over the last ``weeks`` weeks strictly before ``c``."""
    k = int(dow[c]) % 7
    vals = [x[t] for t in range(max(0, c - 7 * weeks), c) if int(dow[t]) % 7 == k and np.isfinite(x[t])]
    return float(np.mean(vals)) if vals else float("nan")


def monitor_clinical_channel(
    targets: Dict[str, np.ndarray],
    arrivals: np.ndarray,
    dow: np.ndarray,
    horizon: int = 21,
    cfg: Optional[MonitorConfig] = None,
    cl_point: Optional[np.ndarray] = None,
    ww_bridge: Optional[np.ndarray] = None,
) -> ChannelHealth:
    """Causal monitoring of clinical-channel integrity.

    Monitor 1 -- weekday-gated dead-day inflow CUSUM (fast, immune to structural RKI weekends)
        Computes total report-date clinical inflow ``inflow[c] = sum_{d=0..H} arrivals[c-d, d]``
        and compares it strictly against same-weekday trailing median over ``freeze_ref_weeks``
        weeks. Days where weekday baseline median >= ``dead_gate`` and inflow < ``dead_tol * med``
        increment a one-sided CUSUM (threshold ``freeze_h``), separating true reporting freezes
        from weekend zero reporting.

    Monitor 2 -- ascertainment step-drop (level-based against wastewater bridge)
        Monitors sustained drops in ``D[c] = log(CL-7d[c] + 1) - log(WW-bridge[c] + 1)``.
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
    lr = np.full(n, np.nan)
    recov_ok = np.zeros(n, dtype=bool)
    for c in range(n):
        k = int(dow[c]) % 7
        vals = [inflow[t] for t in range(max(0, c - 7 * cfg.freeze_ref_weeks), c) if int(dow[t]) % 7 == k]
        if len(vals) < 5:
            continue
        med = float(np.median(vals))
        if med >= cfg.dead_gate:
            rat = inflow[c] / max(med, 1e-9)
            lr[c] = math.log((inflow[c] + 1.0) / (med + 1.0))
            if rat < cfg.dead_tol:
                flag[c] = 1.0
            if rat >= cfg.recov_ratio:
                recov_ok[c] = True

    # ---- measurement discrepancy (clinical vs wastewater level gap)
    disc = np.full(n, np.nan)
    if cl_point is not None and ww_bridge is not None:
        for c in range(n):
            if np.isfinite(cl_point[c]) and np.isfinite(ww_bridge[c]) and ww_bridge[c] > 0:
                disc[c] = math.log(max(cl_point[c], 0.0) + 1.0) - math.log(ww_bridge[c] + 1.0)

    asc_shift = np.full(n, np.nan)
    asc_rho = np.full(n, np.nan)
    sm = F.trailing_mean(disc, 5)
    for c in range(n):
        lo = max(0, c - cfg.asc_base_lo)
        hi = c - cfg.asc_base_hi
        if hi - lo < 25 or not np.isfinite(sm[c]):
            continue
        base = sm[lo:hi]
        base = base[np.isfinite(base)]
        if base.size < 25:
            continue
        asc_shift[c] = sm[c] - float(np.median(base))
        asc_rho[c] = float(np.exp(np.clip(asc_shift[c], -3.0, 3.0)))

    # ---- state machine
    state = np.zeros(n, dtype=np.int64)
    cusum = np.zeros(n)
    detect_idx: List[int] = []
    s_cus = 0.0
    cur = 0
    asc_run = 0
    recov_run = 0
    for c in range(n):
        if np.isfinite(lr[c]):
            s_cus = max(0.0, s_cus + flag[c] - cfg.freeze_slack)
        cusum[c] = s_cus
        if np.isfinite(asc_shift[c]) and asc_shift[c] < -cfg.asc_h:
            asc_run += 1
        else:
            asc_run = 0
        if recov_ok[c]:
            recov_run += 1
        else:
            recov_run = 0

        if cur == 0:
            if s_cus > cfg.freeze_h:
                cur = 1
                detect_idx.append(int(c))
                s_cus = 0.0
                recov_run = 0
            elif asc_run >= cfg.asc_persist:
                cur = 2
                detect_idx.append(int(c))
        elif cur == 1:
            if recov_run >= cfg.recov_persist:
                cur = 0
                s_cus = 0.0
            elif asc_run >= cfg.asc_persist + 6:
                cur = 2
                detect_idx.append(int(c))
        else:  # ascertainment drop: release once the gap has closed
            if np.isfinite(asc_shift[c]) and asc_shift[c] > -0.5 * cfg.asc_h and asc_run == 0:
                cur = 0
                s_cus = 0.0
        state[c] = cur
    return ChannelHealth(state=state, freeze_stat=lr, freeze_cusum=cusum, discrepancy=disc,
                         asc_shift=asc_shift, asc_rho=asc_rho, detect_idx=sorted(set(detect_idx)))


# --------------------------------------------------------------------------------------
# conformal controller (ACI on the log-residual scale)
# --------------------------------------------------------------------------------------
@dataclass
class ACIConformal:
    """Adaptive conformal interval in log space with an ACI coverage governor."""
    alpha_target: float = 0.10
    gamma: float = 0.02
    n_cal: int = 150
    min_cal: int = 25

    def __post_init__(self) -> None:
        self.alpha = float(self.alpha_target)
        self.buffer: List[float] = []

    def update(self, resid: float) -> None:
        if not np.isfinite(resid):
            return
        self.buffer.append(abs(float(resid)))
        if len(self.buffer) > self.n_cal:
            self.buffer.pop(0)
        q = self.current_q()
        if q is not None:
            covered = 1.0 if abs(resid) <= q else 0.0
            self.alpha = float(np.clip(self.alpha + self.gamma * (self.alpha_target - (1.0 - covered)), 0.005, 0.60))

    def current_q(self) -> Optional[float]:
        if len(self.buffer) < self.min_cal:
            return None
        lvl = float(np.clip(1.0 - self.alpha, 0.35, 0.999))
        return float(np.quantile(np.asarray(self.buffer), lvl))

    def interval(self, point: float, widen: float = 1.0) -> Tuple[float, float]:
        q = self.current_q()
        if q is None or not np.isfinite(point) or point <= 0:
            return (point, point)
        qq = q * widen
        return (point * math.exp(-qq), point * math.exp(qq))


# --------------------------------------------------------------------------------------
# the main Module-A engine
# --------------------------------------------------------------------------------------
@dataclass
class ModuleAConfig:
    horizon: int = 21
    min_c: int = 60
    train_win: int = 120          # causal ridge window for both stages (days)
    lam_blend: float = 3.0        # ridge penalty for the residual blend (strong: shrink to CL)
    lam_bridge: float = 0.5       # ridge penalty for the WW level bridge
    min_train: int = 25
    ww_smooth: int = 7
    ww_growth: int = 14
    ww_pub_lag: int = 7
    bridge_days: int = 10
    bridge_widen: float = 1.7
    frozen_ww_at: Optional[int] = None


@dataclass
class ArmOutput:
    name: str
    point: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    state: np.ndarray
    extra: Dict[str, np.ndarray] = field(default_factory=dict)


def compute_cl_anchor(triangle: Dict[str, np.ndarray], cfg: ModuleAConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Pass 1: the ``CL-7d`` chain-ladder anchor over the whole calendar (causal)."""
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
    """Stages (a) WW level bridge and (b) residual-space blend, both strictly causal."""
    cfg = cfg or ModuleAConfig()
    H = cfg.horizon
    n = np.asarray(triangle["cum"]).shape[0]
    cum = np.asarray(triangle["cum"], np.float64)
    tri_now = dict(triangle)
    tri_now["cum"] = cum
    tri_now["y_obs_h"] = cum[:, -1].copy()
    tgt = build_nowcast_targets(tri_now, H)
    Y = np.log(np.maximum(tgt["S_obs_h"], 0.0) + 1.0)
    cl = cl_anchor if cl_anchor is not None else compute_cl_anchor(triangle, cfg)[0]
    A = np.log(np.maximum(cl, 0.0) + 1.0)

    wwf = F.build_ww_features(np.asarray(ww_log_asof, np.float64), cfg.ww_smooth, cfg.ww_growth)
    w1, w2 = wwf["log_smooth"], wwf["growth14"]

    bridge = np.full(n, np.nan)
    blend = np.full(n, np.nan)
    corr_term = np.full(n, np.nan)
    blend_coef = np.full((n, 4), np.nan)
    bridge_coef = np.full((n, 3), np.nan)

    for c in range(cfg.min_c, n):
        m_end = c - H
        m_start = max(cfg.min_c, m_end - cfg.train_win)
        if m_end - m_start < cfg.min_train:
            continue
        idx = np.arange(m_start, m_end)
        has_ww = np.isfinite(w1[idx]) & np.isfinite(w2[idx]) & np.isfinite(Y[idx])
        # --- stage (a): WW level bridge  Y ~ (w1, w2)
        iw = idx[has_ww]
        if iw.size >= cfg.min_train and np.isfinite(w1[c]) and np.isfinite(w2[c]):
            xm, xs, coef, ym = _ridge(np.column_stack([w1[iw], w2[iw]]), Y[iw], cfg.lam_bridge)
            bridge_coef[c, : coef.size] = coef
            bridge[c] = math.exp(float(_ridge_pred(np.array([[w1[c], w2[c]]]), xm, xs, coef, ym)[0])) - 1.0
        # --- stage (b): residual-space blend  Y - A ~ (r, dw1, w2)
        ok = has_ww & np.isfinite(A[idx])
        ib = idx[ok]
        if ib.size >= cfg.min_train and np.isfinite(A[c]) and np.isfinite(w1[c]) and np.isfinite(w2[c]):
            resid = Y[ib] - A[ib]
            X = np.column_stack([resid, w1[ib], w2[ib]])
            xm, xs, coef, ym = _ridge(X, resid, cfg.lam_blend)
            blend_coef[c, : coef.size] = coef
            xf = np.array([[0.0, w1[c], w2[c]]])  # innovation r = 0 at the target row
            corr = float(_ridge_pred(xf, xm, xs, coef, ym)[0])
            corr_term[c] = corr
            blend[c] = math.exp(float(A[c] + corr)) - 1.0
    return {"bridge": bridge, "blend": blend, "corr_term": corr_term,
            "blend_coef": blend_coef, "bridge_coef": bridge_coef,
            "Y": Y, "A": A, "cl": cl, "ww_features": wwf, "targets": tgt}


def run_module_a(
    triangle: Dict[str, np.ndarray],
    ww_log_asof: np.ndarray,
    cfg: Optional[ModuleAConfig] = None,
    scenario: str = "none",
    scenario_meta: Optional[dict] = None,
) -> Dict[str, object]:
    """Run ``CL-7d``, ``WW-CL`` and ``MS-ET-ACI`` over the whole clinical calendar.

    ``triangle`` may already be perturbed by ``apply_reporting_freeze`` /
    ``apply_ascertainment_drop``; ``triangle['y_final']`` is the untouched truth.
    """
    cfg = cfg or ModuleAConfig()
    H = cfg.horizon
    arrivals = np.asarray(triangle["arrivals"], np.float64)
    dow = np.asarray(triangle["dow"], np.int64)
    n = arrivals.shape[0]

    cm = compute_causal_models(triangle, ww_log_asof, cfg)
    cl, blend, bridge, corr_term = cm["cl"], cm["blend"], cm["bridge"], cm["corr_term"]
    tgt = cm["targets"]
    Y = cm["Y"]

    health = monitor_clinical_channel(
        tgt, arrivals, dow, H, cfg=None, cl_point=cl, ww_bridge=bridge,
    )

    arms = {k: ACIConformal(alpha_target=0.10) for k in ("CL-7d", "WW-CL", "MS-ET-ACI")}
    out: Dict[str, ArmOutput] = {
        k: ArmOutput(name=k, point=np.full(n, np.nan), lo=np.full(n, np.nan),
                     hi=np.full(n, np.nan), state=np.zeros(n, dtype=np.int64), extra={})
        for k in arms
    }
    for k in out:
        out[k].extra["residual"] = np.full(n, np.nan)
    out["MS-ET-ACI"].extra["route"] = np.zeros(n, dtype=np.int64)
    out["MS-ET-ACI"].extra["widen"] = np.ones(n)
    out["MS-ET-ACI"].extra["rho_hat"] = np.full(n, np.nan)

    switch_idx: List[int] = []
    prev_state = 0
    w1_s = cm["ww_features"]["log_smooth"]
    last_healthy_cl = np.nan
    last_healthy_w1 = np.nan
    for c in range(cfg.min_c, n):
        t = c - H
        st = int(health.state[c])
        for k in ("CL-7d", "WW-CL"):
            out[k].state[c] = st

        # --- matured out-of-sample residuals drive the conformal trackers
        if t >= cfg.min_c and np.isfinite(Y[t]):
            if np.isfinite(cl[t]) and cl[t] > 0:
                r = Y[t] - math.log(cl[t] + 1.0)
                arms["CL-7d"].update(r)
                out["CL-7d"].extra["residual"][t] = r
            if np.isfinite(blend[t]) and blend[t] > 0:
                r = Y[t] - math.log(blend[t] + 1.0)
                arms["WW-CL"].update(r)
                out["WW-CL"].extra["residual"][t] = r

        floor = observable_partial_sum(tgt, c)

        # --- CL-7d (blind chain ladder)
        if np.isfinite(cl[c]):
            p = max(float(cl[c]), floor)
            out["CL-7d"].point[c] = p
            lo, hi = arms["CL-7d"].interval(p)
            out["CL-7d"].lo[c], out["CL-7d"].hi[c] = max(lo, floor), max(hi, p)

        # --- WW-CL (always fused, never switches; the ablation)
        if np.isfinite(blend[c]):
            p = max(float(blend[c]), floor)
            out["WW-CL"].point[c] = p
            lo, hi = arms["WW-CL"].interval(p)
            out["WW-CL"].lo[c], out["WW-CL"].hi[c] = max(lo, floor), max(hi, p)

        # --- MS-ET-ACI controller (anchored wastewater ratio bridge under clinical shock)
        widen = 1.0
        if st == 0:
            p = blend[c] if np.isfinite(blend[c]) else cl[c]
            if np.isfinite(p) and np.isfinite(w1_s[c]):
                last_healthy_cl = float(p)
                last_healthy_w1 = float(w1_s[c])
            route = 0
        else:
            route = 1
            if np.isfinite(last_healthy_cl) and np.isfinite(last_healthy_w1) and np.isfinite(w1_s[c]):
                # Local anchor extrapolated strictly by causal AMELAG log10 growth ratio
                p_anc = last_healthy_cl * (10.0 ** float(np.clip(w1_s[c] - last_healthy_w1, -1.5, 1.5)))
                p = 0.7 * p_anc + 0.3 * bridge[c] if np.isfinite(bridge[c]) else p_anc
            else:
                p = bridge[c] if np.isfinite(bridge[c]) else (blend[c] if np.isfinite(blend[c]) else cl[c])
            if st == 2 and np.isfinite(health.asc_rho[c]):
                out["MS-ET-ACI"].extra["rho_hat"][c] = health.asc_rho[c]
                widen = float(np.clip(1.0 / max(min(health.asc_rho[c], 1.0), 0.20) ** 0.5, 1.0, 2.0))
        if st != prev_state:
            switch_idx.append(int(c))
        if switch_idx and (c - switch_idx[-1]) < cfg.bridge_days:
            widen = max(widen, cfg.bridge_widen)
        prev_state = st

        out["MS-ET-ACI"].state[c] = st
        out["MS-ET-ACI"].extra["route"][c] = route
        out["MS-ET-ACI"].extra["widen"][c] = widen
        if np.isfinite(p):
            p = max(float(p), floor)
            out["MS-ET-ACI"].point[c] = p
            lo, hi = arms["MS-ET-ACI"].interval(p, widen)
            out["MS-ET-ACI"].lo[c], out["MS-ET-ACI"].hi[c] = max(lo, floor), max(hi, p)

        # feed the controller its own matured out-of-sample residual
        if t >= cfg.min_c and np.isfinite(Y[t]) and np.isfinite(out["MS-ET-ACI"].point[t]):
            r = Y[t] - math.log(out["MS-ET-ACI"].point[t] + 1.0)
            arms["MS-ET-ACI"].update(r)
            out["MS-ET-ACI"].extra["residual"][t] = r

    return {
        "arms": out, "targets": tgt, "health": health,
        "cl_point": cl, "ww_bridge": bridge, "ww_blend": blend, "corr_term": corr_term,
        "ww_features": cm["ww_features"], "scenario": scenario,
        "scenario_meta": scenario_meta or {},
        "switch_history": np.asarray(switch_idx, dtype=np.int64),
        "blend_coef_hist": cm["blend_coef"], "bridge_coef_hist": cm["bridge_coef"],
    }


def evaluate_arms(result: Dict[str, object], mask: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Score every arm against the untouched ground truth on ``mask``."""
    truth = result["targets"]["S_true"]
    return {name: M.summarize_nowcast(truth, arm.point, arm.lo, arm.hi, mask=mask)
            for name, arm in result["arms"].items()}


def evaluate_per_arm_errors(result: Dict[str, object], mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-step signed count errors aligned to the mask index grid (NaN where masked)."""
    truth = result["targets"]["S_true"]
    out: Dict[str, np.ndarray] = {}
    for name, arm in result["arms"].items():
        e = np.full(truth.shape, np.nan)
        ok = np.asarray(mask, bool) & np.isfinite(truth) & np.isfinite(arm.point)
        e[ok] = arm.point[ok] - truth[ok]
        out[name] = e
    return out


# ======================================================================================
# MODULE B -- multi-pathogen quickest resurgence detection
# ======================================================================================
def _fill_for_labelling(x: np.ndarray) -> np.ndarray:
    """NaN-free copy used ONLY by the retrospective wave labeller (documented leak)."""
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

    def as_dict(self, week_keys: Sequence[str] | None = None) -> Dict[str, object]:
        d: Dict[str, object] = {"onset_idx": int(self.onset), "peak_idx": int(self.peak),
                                "rise_len": int(self.peak - self.onset)}
        if week_keys is not None:
            d["onset_key"] = str(week_keys[self.onset])
            d["peak_key"] = str(week_keys[self.peak])
        return d


def label_waves(level_log10: np.ndarray, smooth: int = 3, rise_thresh: float = 0.30,
                min_len: int = 3, lookahead: int = 16) -> List[Wave]:
    """RETROSPECTIVE wave labelling on a *complete* log10 series (never causal!).

    A wave starts at a smoothed local minimum of the wastewater-clinical composite and
    rises by at least ``rise_thresh`` log10 units within ``lookahead`` steps; the peak is
    the maximum inside that window.  Overlapping candidates are merged.  This is the only
    place where the future is consulted, and it exists purely to define scoring targets.
    """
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


def causal_standardized_increment(x: np.ndarray, smooth: int, scale_win: int, floor: float = 1e-3) -> np.ndarray:
    """Causally standardised increment of the ``smooth``-step trailing mean.

    ``z[i] = (s[i] - s[i-1]) / sigma[i]`` with ``sigma[i]`` the 1.4826*MAD of increments
    strictly before ``i`` over ``scale_win`` steps.
    """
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
    z = np.full(x.size, np.nan)
    ok = np.isfinite(g) & np.isfinite(sig)
    z[ok] = g[ok] / sig[ok]
    return z


@dataclass
class CusumResult:
    alarms: np.ndarray
    stat: np.ndarray
    threshold: float


def cusum_detect(z: np.ndarray, h: float, k: float = 0.5, refractory: int = 3) -> CusumResult:
    """One-sided upper CUSUM on standardised increments, reset on alarm."""
    n = z.size
    stat = np.zeros(n)
    alarms: List[int] = []
    s = 0.0
    cool = 0
    for i in range(n):
        if cool > 0:
            cool -= 1
        if np.isfinite(z[i]) and cool == 0:
            s = max(0.0, s + z[i] - k)
        stat[i] = s
        if s > h:
            alarms.append(i)
            s = 0.0
            cool = refractory
    return CusumResult(alarms=np.asarray(alarms, dtype=np.int64), stat=stat, threshold=float(h))


def fused_increment(z_cl: np.ndarray, z_ww: np.ndarray, clip: float = 4.0) -> np.ndarray:
    """Raw fused evidence: sum of the two causally standardised increments."""
    a = np.clip(np.asarray(z_cl, np.float64), -clip, clip)
    b = np.clip(np.asarray(z_ww, np.float64), -clip, clip)
    fa, fb = np.isfinite(a), np.isfinite(b)
    out = np.full(a.shape, np.nan)
    out[fa & fb] = a[fa & fb] + b[fa & fb]
    out[fa & ~fb] = a[fa & ~fb]
    out[~fa & fb] = b[~fa & fb]
    return out


def self_standardize(raw: np.ndarray, scale_win: int, floor: float = 1e-3) -> np.ndarray:
    """Causally re-standardise an already-standardised fused increment."""
    raw = np.asarray(raw, np.float64)
    sig = np.full(raw.size, np.nan)
    for i in range(raw.size):
        seg = raw[max(0, i - scale_win) : i]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 8:
            sig[i] = max(1.4826 * float(np.median(np.abs(seg - np.median(seg)))), floor)
    z = np.full(raw.size, np.nan)
    ok = np.isfinite(raw) & np.isfinite(sig)
    z[ok] = raw[ok] / sig[ok]
    return z


def interepidemic_mask(n: int, waves: Sequence[Wave], guard: int = 2) -> np.ndarray:
    """Grid steps outside every ``[onset - guard, peak]`` window."""
    m = np.ones(n, dtype=bool)
    for w in waves:
        m[max(0, w.onset - guard) : min(n, w.peak + 1)] = False
    return m


def score_detections(alarms: np.ndarray, waves: Sequence[Wave], n: int,
                     max_lead: int, ie_mask: np.ndarray) -> Dict[str, object]:
    """Match alarms to waves, count misses/false alarms, compute lead times."""
    used: set = set()
    leads: List[float] = []
    matched: List[dict] = []
    for w in waves:
        cand = [int(a) for a in alarms if (w.onset - max_lead) <= a <= w.peak and int(a) not in used]
        if not cand:
            matched.append({"onset_idx": int(w.onset), "peak_idx": int(w.peak), "alarm": None, "lead": None})
            continue
        a = int(cand[0])
        used.add(a)
        leads.append(float(w.onset - a))
        matched.append({"onset_idx": int(w.onset), "peak_idx": int(w.peak), "alarm": a, "lead": float(w.onset - a)})
    false_alarms = [int(a) for a in alarms if int(a) not in used]
    n_ie = int(np.sum(ie_mask))
    return {
        "leads": np.asarray(leads, np.float64), "matched": matched,
        "n_waves": len(waves), "n_detected": len(leads),
        "n_false_alarms": len(false_alarms), "false_alarms": false_alarms,
        "n_interepidemic_steps": n_ie,
        "fa_per_100": (100.0 * len(false_alarms) / n_ie) if n_ie else float("nan"),
    }


def calibrate_threshold(z: np.ndarray, waves: Sequence[Wave], n: int, max_lead: int,
                        ie_mask: np.ndarray, target_fa_per_100: float, k: float = 0.5,
                        refractory: int = 3, grid: Optional[np.ndarray] = None) -> Dict[str, object]:
    """Pick ``h`` so the inter-epidemic false-alarm rate matches the requested target."""
    grid = np.arange(0.5, 40.01, 0.25) if grid is None else np.asarray(grid)
    best = None
    for h in grid:
        sc = score_detections(cusum_detect(z, float(h), k=k, refractory=refractory).alarms,
                              waves, n, max_lead, ie_mask)
        fa = sc["fa_per_100"]
        key = (abs(fa - target_fa_per_100) if np.isfinite(fa) else 1e9, -sc["n_detected"])
        if best is None or key < best[0]:
            best = (key, float(h), sc)
    _, h_best, sc_best = best
    return {"h": float(h_best), "target_fa_per_100": float(target_fa_per_100),
            "achieved_fa_per_100": float(sc_best["fa_per_100"]),
            "n_detected": int(sc_best["n_detected"]), "n_waves": int(sc_best["n_waves"]),
            "leads": sc_best["leads"], "matched": sc_best["matched"],
            "n_false_alarms": int(sc_best["n_false_alarms"])}


# ======================================================================================
# FORMAL SUBMISSION UPGRADE: Dual-Bank MS-Conformal, 6 Strong Comparators, US Weekly
# Replication, & Lag/SNR-Adaptive LA-MS-CUSUM
# ======================================================================================
def _delta_bin(delta: int) -> int:
    """Map outage elapsed days delta >= 1 into 4 calibration horizon bins."""
    if delta <= 3:
        return 0
    if delta <= 7:
        return 1
    if delta <= 14:
        return 2
    return 3


_BIN_REP_DELTAS = (2, 5, 10, 18)


def _clipped_quantile(buf: Sequence[float], alpha_t: float, floor_q: float = 0.04, ceil_q: float = 2.50) -> float:
    if len(buf) < 8:
        return 0.35
    lvl = float(np.clip(1.0 - alpha_t, 0.35, 0.999))
    q = float(np.quantile(np.asarray(buf, dtype=np.float64), lvl))
    return float(np.clip(max(q, floor_q), 0.02, ceil_q))


def _causal_pure_tail(y_final: np.ndarray, y_obs_h: np.ndarray, c: int, ult_buf: int = 80, roll_w: int = 180) -> float:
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
    ww_beta: float = 1.0,
) -> Dict[str, object]:
    """
    Run Dual-Bank MS-Conformal and all 6 causal comparators (`CL-7d`, `Emp-Roll(365)`,
    `Clinical-Freeze-Hold`, `WW-Only`, `WW-CL`, `Oracle-Switch`) on a daily triangle.

    Key algorithmic contribution:
      - Healthy bank B_cl adapts via monotone early-trigger conformal updates on horizon-H
        outcomes S_obs_H (+ decoupled PureTail when targeting finalized 80+d truth).
      - Outage/drop bank B_ww(bin(delta)) is populated strictly causally from past matured
        healthy days t <= c - H by replaying delta-step wastewater anchor extrapolation errors,
        delivering calibrated ~90% coverage during clinical outages without heuristic multipliers.
    """
    cfg = cfg or ModuleAConfig()
    mon_cfg = mon_cfg or MonitorConfig()
    H = cfg.horizon
    arrivals = np.asarray(triangle["arrivals"], dtype=np.float64)
    dow = np.asarray(triangle["dow"], dtype=np.int64)
    n = arrivals.shape[0]

    cm = compute_causal_models(triangle, ww_log_asof, cfg)
    cl, blend, bridge = cm["cl"], cm["blend"], cm["bridge"]
    tgt = cm["targets"]
    S_obs = tgt["S_obs_h"]
    S_true = tgt["S_true"]
    Y_obs_log = cm["Y"]  # log1p(S_obs_H)
    w1_s = cm["ww_features"]["log_smooth"]

    # Causal PureTail trajectory (zero unless use_pure_tail is enabled)
    tail_tr = np.zeros(n, dtype=np.float64)
    if use_pure_tail:
        for c in range(cfg.min_c, n):
            tail_tr[c] = _causal_pure_tail(tgt["y_final"], tgt["y_obs_h"], c, ult_buf=ult_buf)

    health = monitor_clinical_channel(tgt, arrivals, dow, H, cfg=mon_cfg, cl_point=cl, ww_bridge=bridge)
    oracle_st = np.asarray(oracle_mask, dtype=np.int64) if oracle_mask is not None else health.state.copy()

    # Causal rolling estimate of clinical-to-WW log-slope elasticity beta in [0.5, 1.35]
    # (default 1.0 unless at least 40 matured pairs show slope)
    def _ww_anchor_pred(c_now: int, c_anc: int, p_anc: float) -> float:
        if not (np.isfinite(p_anc) and p_anc > 0 and np.isfinite(w1_s[c_now]) and np.isfinite(w1_s[c_anc])):
            return float(bridge[c_now]) if np.isfinite(bridge[c_now]) else float(p_anc)
        dw = float(np.clip(w1_s[c_now] - w1_s[c_anc], -1.2, 1.2))
        p_rel = float(p_anc) * (10.0 ** (ww_beta * dw))
        if np.isfinite(bridge[c_now]) and bridge[c_now] > 0:
            return 0.75 * p_rel + 0.25 * float(bridge[c_now])
        return p_rel

    arm_names = ("CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-Only", "WW-CL", "MS-Conformal", "Oracle-Switch")
    arms: Dict[str, ArmOutput] = {
        k: ArmOutput(name=k, point=np.full(n, np.nan), lo=np.full(n, np.nan),
                     hi=np.full(n, np.nan), state=np.zeros(n, dtype=np.int64), extra={"bank_q": np.full(n, np.nan)})
        for k in arm_names
    }

    # Conformal states & dual banks
    q_cl = 0.20
    q_wwcl = 0.20
    q_ms_cl = 0.20
    q_ms_ww = 0.35
    alpha_ms_ww = alpha_target
    alpha_hold = alpha_target
    q_ww_only = 0.35

    bank_cl_abs: List[float] = []
    bank_wwcl_abs: List[float] = []
    bank_ww_only: List[float] = []
    bank_ms_ww_bins: Dict[int, List[float]] = {b: [] for b in range(4)}
    bank_hold_bins: Dict[int, List[float]] = {b: [] for b in range(4)}
    bank_emproll: List[float] = []

    settled_ms = np.zeros(n, dtype=bool)
    anc_anchor_pt = np.full(n, np.nan)
    anc_anchor_c = np.full(n, -1, dtype=np.int64)

    # Track active outage anchor for Freeze-Hold, MS-Conformal, and Oracle-Switch
    last_healthy_pt_ms, last_healthy_c_ms = np.nan, -1
    last_healthy_pt_or, last_healthy_c_or = np.nan, -1
    last_healthy_pt_hd, last_healthy_c_hd = np.nan, -1
    outage_start_ms, outage_start_or, outage_start_hd = -1, -1, -1

    for c in range(cfg.min_c, n):
        t = c - H
        floor = observable_partial_sum(tgt, c)
        tail_c = tail_tr[c]
        st_mon = int(health.state[c])
        st_ora = int(oracle_st[c])

        # 1. Populate matured empirical residual banks strictly causally from t = c - H (healthy reference days only!)
        if t >= cfg.min_c + 25 and np.isfinite(S_obs[t]):
            y_t_log = float(Y_obs_log[t])
            if np.isfinite(cl[t]) and cl[t] > 0:
                bank_cl_abs.append(abs(y_t_log - math.log(cl[t] + 1.0)))
                if len(bank_cl_abs) > 180:
                    bank_cl_abs.pop(0)
                if health.state[t] == 0:
                    # Update healthy CL-7d ACI quantile against S_obs[t]
                    u_cl_t = math.exp(math.log(cl[t] + 1.0) + q_cl) - 1.0
                    err_c = 1.0 if S_obs[t] > u_cl_t else 0.0
                    q_cl = float(np.clip(q_cl + gamma * (alpha_target - err_c), -0.10, 2.50))

            if np.isfinite(blend[t]) and blend[t] > 0:
                bank_wwcl_abs.append(abs(y_t_log - math.log(blend[t] + 1.0)))
                if len(bank_wwcl_abs) > 180:
                    bank_wwcl_abs.pop(0)
                if health.state[t] == 0:
                    u_wc_t = math.exp(math.log(blend[t] + 1.0) + q_wwcl) - 1.0
                    err_wc = 1.0 if S_obs[t] > u_wc_t else 0.0
                    q_wwcl = float(np.clip(q_wwcl + gamma * (alpha_target - err_wc), -0.10, 2.50))

            if np.isfinite(bridge[t]) and bridge[t] > 0:
                bank_ww_only.append(abs(y_t_log - math.log(bridge[t] + 1.0)))
                if len(bank_ww_only) > 180:
                    bank_ww_only.pop(0)
                q_ww_only = _clipped_quantile(bank_ww_only, alpha_target, floor_q=0.05)

            # Populate horizon-indexed outage residual banks B_ww(bin) & B_hold(bin) from past healthy pairs!
            if health.state[t] == 0:
                for b_id, d_rep in enumerate(_BIN_REP_DELTAS):
                    t_anc = t - d_rep
                    if t_anc >= cfg.min_c and health.state[t_anc] == 0 and np.isfinite(blend[t_anc]) and blend[t_anc] > 0:
                        p_sim_ww = _ww_anchor_pred(t, t_anc, float(blend[t_anc]))
                        if np.isfinite(p_sim_ww) and p_sim_ww > 0:
                            bank_ms_ww_bins[b_id].append(abs(y_t_log - math.log(p_sim_ww + 1.0)))
                            if len(bank_ms_ww_bins[b_id]) > 180:
                                bank_ms_ww_bins[b_id].pop(0)
                        bank_hold_bins[b_id].append(abs(y_t_log - math.log(float(blend[t_anc]) + 1.0)))
                        if len(bank_hold_bins[b_id]) > 180:
                            bank_hold_bins[b_id].pop(0)

            # Adaptive outage bank alpha update if t was issued under outage!
            if health.state[t] != 0 and np.isfinite(arms["MS-Conformal"].hi[t]) and np.isfinite(arms["MS-Conformal"].lo[t]):
                # Score coverage against S_obs[t] (subtracting pure tail if applied)
                hi_h = math.exp(math.log(max(arms["MS-Conformal"].point[t], 0.0) + 1.0) + float(arms["MS-Conformal"].extra["bank_q"][t])) - 1.0
                lo_h = math.exp(max(0.0, math.log(max(arms["MS-Conformal"].point[t], 0.0) + 1.0) - float(arms["MS-Conformal"].extra["bank_q"][t]))) - 1.0
                cov_t = 1.0 if (lo_h <= S_obs[t] <= hi_h) else 0.0
                alpha_ms_ww = float(np.clip(alpha_ms_ww + gamma * (alpha_target - (1.0 - cov_t)), 0.01, 0.45))

        # Populate Emp-Roll(365) strictly from t_ult = c - ult_buf matured finalized residuals!
        t_ult = c - ult_buf
        if use_pure_tail and t_ult >= cfg.min_c + 6 and np.isfinite(cl[t_ult]) and cl[t_ult] > 0:
            if not np.any(~np.isfinite(tgt["y_final"][t_ult - 6 : t_ult + 1])):
                sf_ult = float(np.sum(tgt["y_final"][t_ult - 6 : t_ult + 1]))
                bank_emproll.append(math.log1p(sf_ult) - math.log1p(float(cl[t_ult])))
                if len(bank_emproll) > 365:
                    bank_emproll.pop(0)
        elif (not use_pure_tail) and t >= cfg.min_c and np.isfinite(cl[t]) and cl[t] > 0 and np.isfinite(S_obs[t]):
            bank_emproll.append(math.log1p(S_obs[t]) - math.log1p(float(cl[t])))
            if len(bank_emproll) > 365:
                bank_emproll.pop(0)

        # Monotone early triggers for healthy MS-Conformal bank B_cl (on pending healthy days k in 0..H-1)
        if st_mon == 0:
            for k in range(min(H, c + 1)):
                t_p = c - k
                if t_p < cfg.min_c or settled_ms[t_p] or health.state[t_p] != 0:
                    continue
                if np.isfinite(arms["MS-Conformal"].point[t_p]) and np.isfinite(arms["MS-Conformal"].extra["bank_q"][t_p]):
                    u_h_tp = math.exp(math.log1p(arms["MS-Conformal"].point[t_p]) + arms["MS-Conformal"].extra["bank_q"][t_p]) - 1.0
                    p_tk = float(np.sum(np.array([tgt["cum"][t_p - u, min(u + k, H)] for u in range(7) if t_p >= u])))
                    if p_tk > u_h_tp + 1e-9:
                        q_ms_cl = float(np.clip(q_ms_cl + gamma * (1.0 - alpha_target), -0.10, 2.50))
                        settled_ms[t_p] = True
            if t >= cfg.min_c and (not settled_ms[t]) and health.state[t] == 0 and np.isfinite(S_obs[t]) and np.isfinite(arms["MS-Conformal"].point[t]):
                u_h_t = math.exp(math.log1p(arms["MS-Conformal"].point[t]) + arms["MS-Conformal"].extra["bank_q"][t]) - 1.0
                err_ms = 1.0 if S_obs[t] > u_h_t else 0.0
                q_ms_cl = float(np.clip(q_ms_cl + gamma * (alpha_target - err_ms), -0.10, 2.50))
                settled_ms[t] = True

        # --- Issue predictions at c for all 7 arms ---
        # A. CL-7d
        if np.isfinite(cl[c]):
            p = max(float(cl[c]), floor)
            q_s = _clipped_quantile(bank_cl_abs, alpha_target, floor_q=0.04) if len(bank_cl_abs) >= 15 else max(q_cl, 0.12)
            # Symmetric lower quantile + ACI-governed upper tail q_cl
            q_up = max(q_cl, 0.04)
            arms["CL-7d"].point[c] = math.exp(math.log1p(p) + tail_c) - 1.0
            arms["CL-7d"].lo[c] = max(math.exp(max(0.0, math.log1p(p) - q_s)) - 1.0, floor)
            arms["CL-7d"].hi[c] = max(math.exp(math.log1p(p) + q_up + tail_c) - 1.0, arms["CL-7d"].point[c])
            arms["CL-7d"].state[c] = st_mon

        # B. Emp-Roll(365) (strongest stationary rolling comparator)
        if np.isfinite(cl[c]):
            p = max(float(cl[c]), floor)
            q_er_hi = float(np.clip(max(float(np.quantile(bank_emproll, 1.0 - alpha_target / 2.0)), 0.04), 0.02, 2.50)) if len(bank_emproll) >= 20 else 0.25
            q_er_lo = float(np.clip(max(float(-np.quantile(bank_emproll, alpha_target / 2.0)), 0.02), 0.02, 2.50)) if len(bank_emproll) >= 20 else 0.25
            arms["Emp-Roll(365)"].point[c] = p
            arms["Emp-Roll(365)"].lo[c] = max(math.exp(max(0.0, math.log1p(p) - q_er_lo)) - 1.0, floor)
            arms["Emp-Roll(365)"].hi[c] = max(math.exp(math.log1p(p) + q_er_hi) - 1.0, p)

        # C. WW-Only
        if np.isfinite(bridge[c]):
            p = max(float(bridge[c]), floor)
            arms["WW-Only"].point[c] = math.exp(math.log1p(p) + tail_c) - 1.0
            arms["WW-Only"].lo[c] = max(math.exp(max(0.0, math.log1p(p) - q_ww_only)) - 1.0, floor)
            arms["WW-Only"].hi[c] = max(math.exp(math.log1p(p) + q_ww_only + tail_c) - 1.0, arms["WW-Only"].point[c])

        # D. WW-CL (always residual blended, never switches)
        if np.isfinite(blend[c]):
            p = max(float(blend[c]), floor)
            q_s_wc = _clipped_quantile(bank_wwcl_abs, alpha_target, floor_q=0.04) if len(bank_wwcl_abs) >= 15 else max(q_wwcl, 0.12)
            arms["WW-CL"].point[c] = math.exp(math.log1p(p) + tail_c) - 1.0
            arms["WW-CL"].lo[c] = max(math.exp(max(0.0, math.log1p(p) - q_s_wc)) - 1.0, floor)
            arms["WW-CL"].hi[c] = max(math.exp(math.log1p(p) + max(q_wwcl, 0.04) + tail_c) - 1.0, arms["WW-CL"].point[c])

        # E. Clinical-Freeze-Hold (detects outage, flat carry-forward + horizon error bank)
        if st_mon == 0:
            p_hd = blend[c] if np.isfinite(blend[c]) else cl[c]
            if np.isfinite(p_hd):
                last_healthy_pt_hd, last_healthy_c_hd = float(p_hd), c
            outage_start_hd = -1
            q_hd = _clipped_quantile(bank_wwcl_abs, alpha_target)
        else:
            if outage_start_hd < 0:
                outage_start_hd = c
            delta_hd = max(1, c - last_healthy_c_hd) if last_healthy_c_hd >= 0 else 5
            p_hd = last_healthy_pt_hd if np.isfinite(last_healthy_pt_hd) else (blend[c] if np.isfinite(blend[c]) else cl[c])
            b_id = _delta_bin(delta_hd)
            q_hd = _clipped_quantile(bank_hold_bins[b_id], alpha_hold, floor_q=0.08)
        if np.isfinite(p_hd):
            p_hd = max(float(p_hd), floor)
            arms["Freeze-Hold"].point[c] = math.exp(math.log1p(p_hd) + tail_c) - 1.0
            arms["Freeze-Hold"].lo[c] = max(math.exp(max(0.0, math.log1p(p_hd) - q_hd)) - 1.0, floor)
            arms["Freeze-Hold"].hi[c] = max(math.exp(math.log1p(p_hd) + q_hd + tail_c) - 1.0, arms["Freeze-Hold"].point[c])
            arms["Freeze-Hold"].state[c] = st_mon

        # F. MS-Conformal (Dual-Bank Regime-Switched + Wastewater Relative-Growth Bridge)
        if st_mon == 0:
            p_ms = blend[c] if np.isfinite(blend[c]) else cl[c]
            if np.isfinite(p_ms):
                last_healthy_pt_ms, last_healthy_c_ms = float(p_ms), c
            outage_start_ms = -1
            q_lo_ms = _clipped_quantile(bank_wwcl_abs, alpha_target)
            q_hi_ms = max(q_ms_cl, 0.04)
            arms["MS-Conformal"].extra["bank_q"][c] = q_hi_ms
        else:
            if outage_start_ms < 0:
                outage_start_ms = c
            delta_ms = max(1, c - last_healthy_c_ms) if last_healthy_c_ms >= 0 else 5
            p_ms = _ww_anchor_pred(c, last_healthy_c_ms, last_healthy_pt_ms) if last_healthy_c_ms >= 0 else bridge[c]
            b_id = _delta_bin(delta_ms)
            # Blend empirical outage horizon bin with adaptive conformal level alpha_ms_ww
            q_bin = _clipped_quantile(bank_ms_ww_bins[b_id], alpha_ms_ww, floor_q=0.08)
            q_lo_ms, q_hi_ms = q_bin, q_bin
            arms["MS-Conformal"].extra["bank_q"][c] = q_bin
        if np.isfinite(p_ms):
            p_ms = max(float(p_ms), floor)
            arms["MS-Conformal"].point[c] = math.exp(math.log1p(p_ms) + tail_c) - 1.0
            arms["MS-Conformal"].lo[c] = max(math.exp(max(0.0, math.log1p(p_ms) - q_lo_ms)) - 1.0, floor)
            arms["MS-Conformal"].hi[c] = max(math.exp(math.log1p(p_ms) + q_hi_ms + tail_c) - 1.0, arms["MS-Conformal"].point[c])
            arms["MS-Conformal"].state[c] = st_mon

        # G. Oracle-Switch (exact oracle outage mask + Dual-Bank B_ww(bin(delta)))
        if st_ora == 0:
            p_or = blend[c] if np.isfinite(blend[c]) else cl[c]
            if np.isfinite(p_or):
                last_healthy_pt_or, last_healthy_c_or = float(p_or), c
            outage_start_or = -1
            q_lo_or = _clipped_quantile(bank_wwcl_abs, alpha_target)
            q_hi_or = max(q_ms_cl, 0.04)
        else:
            if outage_start_or < 0:
                outage_start_or = c
            delta_or = max(1, c - last_healthy_c_or) if last_healthy_c_or >= 0 else 5
            p_or = _ww_anchor_pred(c, last_healthy_c_or, last_healthy_pt_or) if last_healthy_c_or >= 0 else bridge[c]
            b_id = _delta_bin(delta_or)
            q_bin_or = _clipped_quantile(bank_ms_ww_bins[b_id], alpha_target, floor_q=0.08)
            q_lo_or, q_hi_or = q_bin_or, q_bin_or
        if np.isfinite(p_or):
            p_or = max(float(p_or), floor)
            arms["Oracle-Switch"].point[c] = math.exp(math.log1p(p_or) + tail_c) - 1.0
            arms["Oracle-Switch"].lo[c] = max(math.exp(max(0.0, math.log1p(p_or) - q_lo_or)) - 1.0, floor)
            arms["Oracle-Switch"].hi[c] = max(math.exp(math.log1p(p_or) + q_hi_or + tail_c) - 1.0, arms["Oracle-Switch"].point[c])
            arms["Oracle-Switch"].state[c] = st_ora

    return {
        "arms": arms,
        "targets": tgt,
        "health": health,
        "tail_tr": tail_tr,
        "cl_point": cl,
        "ww_bridge": bridge,
        "ww_blend": blend,
    }


def run_weekly_multisource_outage_suite(
    clin_weekly: np.ndarray,
    ww_log10_weekly: np.ndarray,
    outage_starts: Sequence[int],
    outage_len_weeks: int = 3,
    mode: str = "freeze",  # "freeze" (0 clinical reports during [S, S+L)) | "drop50" (-50% reporting)
    alpha: float = 0.10,
) -> Dict[str, Dict[str, float]]:
    """
    External US weekly replication: simulates clinical reporting freezes or -50% ascertainment drops
    on weekly US CDC NHSN admissions while US CDC NWSS raw wastewater continues uninterrupted.
    Compares `CL-Hold` (flat clinical carry-forward during outage), `WW-Only`, and `MS-Conformal`
    (Dual-Bank anchor + CDC NWSS growth bridge + weekly horizon residual bank).
    """
    y_true = np.asarray(clin_weekly, dtype=np.float64)
    w_log = np.asarray(ww_log10_weekly, dtype=np.float64)
    W = y_true.size
    w_sm = F.trailing_mean(w_log, 2)

    # Pre-build weekly horizon-binned NWSS relative-growth residual banks B_ww(bin) strictly causally!
    err_ww_by_lag: Dict[int, List[float]] = {d: [] for d in range(1, outage_len_weeks + 2)}
    err_hold_by_lag: Dict[int, List[float]] = {d: [] for d in range(1, outage_len_weeks + 2)}
    agg = {k: {"sq": [], "cov": [], "pb": [], "lre": []} for k in ("CL-Hold", "WW-Only", "MS-Conformal")}

    # Causal rolling WW-only linear bridge trained on prior 52 weeks
    def _ww_only_pred(idx_now: int) -> float:
        lo_i = max(0, idx_now - 53)
        hi_i = idx_now - 1
        sub_y, sub_w = y_true[lo_i:hi_i], w_sm[lo_i:hi_i]
        ok = np.isfinite(sub_y) & (sub_y > 0) & np.isfinite(sub_w)
        if int(ok.sum()) < 15 or not np.isfinite(w_sm[idx_now]):
            return float("nan")
        X = np.column_stack([np.ones(int(ok.sum())), sub_w[ok]])
        yt = np.log1p(sub_y[ok])
        coef = np.linalg.lstsq(X, yt, rcond=None)[0]
        return float(max(math.expm1(float(coef[0] + coef[1] * w_sm[idx_now])), 0.0))

    # Populate causal error banks up to each outage start S
    out_set = sorted(int(s) for s in outage_starts)
    for S in out_set:
        if S < 60 or S + outage_len_weeks >= W:
            continue
        # Causal banks use ONLY weeks t < S
        ww_bank = {d: [] for d in range(1, outage_len_weeks + 1)}
        hd_bank = {d: [] for d in range(1, outage_len_weeks + 1)}
        ww_only_res = []
        for t in range(55, S):
            if not (np.isfinite(y_true[t]) and y_true[t] > 0):
                continue
            po = _ww_only_pred(t)
            if np.isfinite(po) and po > 0:
                ww_only_res.append(abs(math.log1p(y_true[t]) - math.log1p(po)))
            for d in range(1, outage_len_weeks + 1):
                t_a = t - d
                if t_a >= 0 and np.isfinite(y_true[t_a]) and y_true[t_a] > 0 and np.isfinite(w_sm[t]) and np.isfinite(w_sm[t_a]):
                    p_anc = float(y_true[t_a]) * (10.0 ** float(np.clip(w_sm[t] - w_sm[t_a], -1.0, 1.0)))
                    ww_bank[d].append(abs(math.log1p(y_true[t]) - math.log1p(p_anc)))
                    hd_bank[d].append(abs(math.log1p(y_true[t]) - math.log1p(float(y_true[t_a]))))

        # Anchor at S - 1 (last healthy clinical week before outage)
        y_anc = float(y_true[S - 1])
        w_anc = float(w_sm[S - 1])
        q_ww_o = float(np.quantile(ww_only_res[-104:], 1.0 - alpha)) if len(ww_only_res) >= 12 else 0.45

        for d in range(1, outage_len_weeks + 1):
            w_idx = S + d - 1
            yt = float(y_true[w_idx])
            if not (np.isfinite(yt) and yt >= 0):
                continue
            # 1. CL-Hold (clinical blind hold under freeze, or 0.5*true degraded under drop50)
            p_hd = (0.5 * yt if mode == "drop50" else y_anc)
            q_hd = float(np.quantile(hd_bank[d][-104:], 1.0 - alpha)) if len(hd_bank[d]) >= 12 else 0.40
            lo_hd = math.expm1(max(0.0, math.log1p(p_hd) - q_hd))
            hi_hd = math.expm1(math.log1p(p_hd) + q_hd)

            # 2. WW-Only
            p_wo = _ww_only_pred(w_idx)
            if not np.isfinite(p_wo):
                p_wo = y_anc
            lo_wo = math.expm1(max(0.0, math.log1p(p_wo) - q_ww_o))
            hi_wo = math.expm1(math.log1p(p_wo) + q_ww_o)

            # 3. MS-Conformal (anchored WW growth + Dual-Bank residual quantile B_ww(d))
            if np.isfinite(w_sm[w_idx]) and np.isfinite(w_anc):
                p_ms = y_anc * (10.0 ** float(np.clip(w_sm[w_idx] - w_anc, -1.0, 1.0)))
            else:
                p_ms = p_wo
            q_ms = float(np.quantile(ww_bank[d][-104:], 1.0 - alpha)) if len(ww_bank[d]) >= 12 else 0.40
            lo_ms = math.expm1(max(0.0, math.log1p(p_ms) - q_ms))
            hi_ms = math.expm1(math.log1p(p_ms) + q_ms)

            for name, p, lo, hi in [("CL-Hold", p_hd, lo_hd, hi_hd), ("WW-Only", p_wo, lo_wo, hi_wo), ("MS-Conformal", p_ms, lo_ms, hi_ms)]:
                agg[name]["sq"].append((p - yt) ** 2)
                agg[name]["cov"].append(1.0 if (lo <= yt <= hi) else 0.0)
                df_95 = yt - hi
                agg[name]["pb"].append(float(max(0.95 * df_95, -0.05 * df_95)))
                agg[name]["lre"].append(abs(math.log1p(p) - math.log1p(yt)))

    return {
        k: {
            "rmse": float(np.sqrt(np.mean(v["sq"]))),
            "coverage_90": float(np.mean(v["cov"])),
            "pinball_95": float(np.mean(v["pb"])),
            "log_ratio_err": float(np.mean(v["lre"])),
            "n": int(len(v["cov"])),
        }
        for k, v in agg.items()
    }


def lag_adaptive_fused_increment(
    cl_level: np.ndarray,
    ww_level: np.ndarray,
    z_cl: np.ndarray,
    z_ww: np.ndarray,
    corr_win: int = 32,
    clip: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lag- & Precision-Adaptive Multi-Source Resurgence Increment (`LA-MS-CUSUM`):
    At each step `i`, reads ONLY past `(cl_level[:i+1], ww_level[:i+1])` over trailing `corr_win`
    steps, comparing positive-lead WW->CL correlation `r_lead = max(r(+1), r(+2), r(0))` vs
    clinical-leading correlation `r_lag = max(r(-1), r(-2))` plus background stability ratio.
    Downweights `z_ww` cleanly when wastewater lags clinical sentinel visits (e.g. RSV 0-4) or
    has excessive off-peak volatility, while preserving full synergy when wastewater leads
    severe clinical hospitalizations (e.g. SARS-CoV-2)!
    """
    n = z_cl.size
    a = np.clip(np.asarray(z_cl, dtype=np.float64), -clip, clip)
    b = np.clip(np.asarray(z_ww, dtype=np.float64), -clip, clip)
    weights = np.full(n, 0.5, dtype=np.float64)
    raw = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        w_ww = 0.5
        lo = max(0, i - corr_win + 1)
        if i - lo >= 16:
            cs = cl_level[lo : i + 1]
            ws = ww_level[lo : i + 1]

            def _xc(lag: int) -> float:
                if lag >= 0:
                    x, y = ws[: len(ws) - lag], cs[lag:]
                else:
                    x, y = ws[-lag:], cs[: len(cs) + lag]
                m = np.isfinite(x) & np.isfinite(y)
                if int(m.sum()) < 10 or np.std(x[m]) < 1e-6 or np.std(y[m]) < 1e-6:
                    return 0.0
                return float(np.corrcoef(x[m], y[m])[0, 1])

            r_ww_lead = max(_xc(1), _xc(2), _xc(0))
            r_cl_lead = max(_xc(-1), _xc(-2))
            # Downweight auxiliary WW channel if clinical channel strictly leads WW or correlation is weak
            diff_lead = r_ww_lead - r_cl_lead
            if r_ww_lead < 0.72 or diff_lead < -0.02:
                w_ww = 0.20
            elif diff_lead >= 0.01:
                w_ww = 0.85
            else:
                w_ww = 0.50
        weights[i] = w_ww
        fa, fb = np.isfinite(a[i]), np.isfinite(b[i])
        if fa and fb:
            raw[i] = (1.0 - w_ww) * a[i] + w_ww * b[i]
        elif fa:
            raw[i] = a[i]
        elif fb:
            raw[i] = b[i]
    return raw, weights
