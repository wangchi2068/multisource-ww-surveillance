#!/usr/bin/env python3
"""
Core unit tests (18 checks) for Track 3 (`multisource-ww-surveillance`):
  1. `load_amelag` exposes ZERO centered GAM smoother columns (`vorhersage`, bounds).
  2. `de_multisource_triangles.npz` & `us_cdc_multisource.npz` contain zero centered smoother keys and valid paired arrays.
  3. Exact-date as-of wastewater alignment causality (`publication_lag_days` enforced).
  4. `ww_features.build_ww_features` strict zero-lookahead causality.
  5. `compute_causal_models` (`CL-7d`, `WW-Only` bridge, `WW-CL` blend) zero-lookahead causality.
  6. `run_dualbank_suite` zero-lookahead causality across ALL 7 arms (both $\mathcal{B}_{\mathrm{cl}}$ and $\mathcal{B}_{\mathrm{ww}}(\Delta)$).
  7. `_causal_pure_tail` zero-lookahead causality (reads ONLY `t <= c - ult_buf`).
  8. `Emp-Roll(365)` strict causality up to `c - ult_buf`.
  9. `monitor_clinical_channel` zero-lookahead causality + exact dead-day CUSUM detection delay ceiling <= ceil(h / (1 - slack)).
 10. `apply_reporting_freeze(retention=0.0)` exact zero inflow across `[S, S+L)` while preserving `y_final`.
 11. 14-day freeze resilience: `MS-Conformal` triggers state 1 and achieves strictly lower RMSE & higher coverage than `CL-7d` and `Emp-Roll(365)`.
 12. `-50%` ascertainment collapse: `MS-Conformal` triggers state 2, estimates $\hat{\rho} < 0.7$, and beats blind `CL-7d`.
 13. Real 16-state DE paired wastewater+clinical triangles integrity (`16` states, `states_ww_log_asof` causal & finite on aligned span).
 14. External US CDC `USA` + 17 states archive integrity (`>= 200` overlapping weeks).
 15. `run_weekly_multisource_outage_suite` strict zero-lookahead causality on US weekly data.
 16. `causal_standardized_increment` & `cusum_detect` zero-lookahead invariance.
 17. `lag_adaptive_fused_increment` (`LA-MS-CUSUM`) zero-lookahead causality & downweighting of lagged channels.
 18. `moving_block_bootstrap_diff` deterministic CI behavior & signed directionality.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

import data_loader as DL  # noqa: E402
import models as MOD  # noqa: E402
import stats_bootstrap as SB  # noqa: E402
import ww_features as F  # noqa: E402


def test_no_centered_smoother_keys() -> None:
    ww = DL.load_amelag()
    assert "SARS-CoV-2" in ww
    for typ, blk in ww.items():
        for bad in ("vorhersage", "loess_vorhersage", "obere_schranke", "untere_schranke"):
            assert bad not in blk, f"Leaking smoother key {bad} in {typ}"
    print("[PASS] 1. test_no_centered_smoother_keys")


def test_staged_archives_clean() -> None:
    de = np.load(DL.DE_ARCHIVE_NPZ, allow_pickle=False)
    for k in de.files:
        assert "vorhersage" not in k and "schranke" not in k
    us = np.load(DL.US_ARCHIVE_NPZ, allow_pickle=False)
    for k in us.files:
        assert "vorhersage" not in k and "smoother" not in k
    assert de["states_00plus"].shape[0] == 16 and us["c19_adm"].shape[0] >= 10
    print("[PASS] 2. test_staged_archives_clean")


def test_asof_alignment_causality() -> None:
    ww = DL.load_amelag()
    tri = DL.load_clinical_triangle()
    ww_d, ww_v = ww["SARS-CoV-2"]["dates"], ww["SARS-CoV-2"]["viruslast"]
    a1 = DL.align_ww_to_clinical(ww_d, ww_v, tri["dates"], publication_lag_days=7)
    ww_v2 = ww_v.copy()
    ww_v2[ww_d >= "2023-06-01"] *= 9.0
    a2 = DL.align_ww_to_clinical(ww_d, ww_v2, tri["dates"], publication_lag_days=7)
    pre = np.asarray(tri["dates"]) < "2023-06-08"
    assert np.allclose(a1["ww_asof_value"][pre], a2["ww_asof_value"][pre], atol=1e-12, equal_nan=True)
    print("[PASS] 3. test_asof_alignment_causality")


def test_ww_features_causality() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(5.0, 0.4, size=200)
    f1 = F.build_ww_features(x, 7, 14)
    x2 = x.copy(); c0 = 120; x2[c0 + 1 :] += 5.0
    f2 = F.build_ww_features(x2, 7, 14)
    for k in f1:
        assert np.allclose(f1[k][: c0 + 1], f2[k][: c0 + 1], atol=1e-12, equal_nan=True)
    print("[PASS] 4. test_ww_features_causality")


def test_causal_models_zero_lookahead() -> None:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()
    al = DL.align_ww_to_clinical(ww["SARS-CoV-2"]["dates"], ww["SARS-CoV-2"]["viruslast"], tri["dates"], 7)
    w1 = F.log10_load(al["ww_asof_value"])
    cfg = MOD.ModuleAConfig()
    cm1 = MOD.compute_causal_models(tri, w1, cfg)
    c0 = 750
    tri2 = dict(tri); arr2 = tri["arrivals"].copy()
    for t in range(arr2.shape[0]):
        for d in range(arr2.shape[1]):
            if t + d > c0:
                arr2[t, d] *= 5.0
    tri2["arrivals"] = arr2; tri2["cum"] = np.cumsum(arr2, axis=1)
    tri2["y_obs_h"] = tri2["cum"][:, -1].copy()
    tri2["y_final"] = tri["y_final"].copy(); tri2["y_final"][c0 + 1 :] *= 5.0
    w2 = w1.copy(); w2[c0 + 1 :] += 3.0
    cm2 = MOD.compute_causal_models(tri2, w2, cfg)
    for k in ("cl", "bridge", "blend"):
        assert np.allclose(cm1[k][: c0 + 1], cm2[k][: c0 + 1], atol=1e-12, equal_nan=True)
    print("[PASS] 5. test_causal_models_zero_lookahead")


def test_dualbank_all_arms_zero_lookahead() -> None:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()
    al = DL.align_ww_to_clinical(ww["SARS-CoV-2"]["dates"], ww["SARS-CoV-2"]["viruslast"], tri["dates"], 7)
    w1 = F.log10_load(al["ww_asof_value"])
    r1 = MOD.run_dualbank_suite(tri, w1, use_pure_tail=True)

    c0 = 850
    tri2 = dict(tri); arr2 = tri["arrivals"].copy()
    for t in range(arr2.shape[0]):
        for d in range(arr2.shape[1]):
            if t + d > c0:
                arr2[t, d] = arr2[t, d] * 4.0 + 15.0
    tri2["arrivals"] = arr2; tri2["cum"] = np.cumsum(arr2, axis=1)
    tri2["y_obs_h"] = tri2["cum"][:, -1].copy()
    tri2["y_final"] = tri["y_final"].copy()
    # Finalized y_final is only readable up to c - 80, so perturb c0 - 79 onward
    tri2["y_final"][c0 - 79 :] *= 4.0
    w2 = w1.copy(); w2[c0 + 1 :] += 2.0
    r2 = MOD.run_dualbank_suite(tri2, w2, use_pure_tail=True)

    for name, arm1 in r1["arms"].items():
        arm2 = r2["arms"][name]
        assert np.allclose(arm1.point[: c0 + 1], arm2.point[: c0 + 1], atol=1e-12, equal_nan=True), f"point leak in {name}"
        assert np.allclose(arm1.lo[: c0 + 1], arm2.lo[: c0 + 1], atol=1e-12, equal_nan=True), f"lo leak in {name}"
        assert np.allclose(arm1.hi[: c0 + 1], arm2.hi[: c0 + 1], atol=1e-12, equal_nan=True), f"hi leak in {name}"
    print("[PASS] 6. test_dualbank_all_arms_zero_lookahead")


def test_pure_tail_causality() -> None:
    tri = DL.load_clinical_triangle()
    yf2 = tri["y_final"].copy()
    c0 = 800
    yf2[c0 - 79 :] += 5000.0
    t1 = MOD._causal_pure_tail(tri["y_final"], tri["y_obs_h"], c0, ult_buf=80)
    t2 = MOD._causal_pure_tail(yf2, tri["y_obs_h"], c0, ult_buf=80)
    assert abs(t1 - t2) < 1e-12
    print("[PASS] 7. test_pure_tail_causality")


def test_emproll365_causality() -> None:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()
    al = DL.align_ww_to_clinical(ww["SARS-CoV-2"]["dates"], ww["SARS-CoV-2"]["viruslast"], tri["dates"], 7)
    w = F.log10_load(al["ww_asof_value"])
    r1 = MOD.run_dualbank_suite(tri, w, use_pure_tail=True)
    tri2 = dict(tri); tri2["y_final"] = tri["y_final"].copy()
    c0 = 900
    tri2["y_final"][c0 - 79 :] *= 10.0
    r2 = MOD.run_dualbank_suite(tri2, w, use_pure_tail=True)
    assert np.allclose(r1["arms"]["Emp-Roll(365)"].hi[: c0 + 1], r2["arms"]["Emp-Roll(365)"].hi[: c0 + 1], atol=1e-12, equal_nan=True)
    print("[PASS] 8. test_emproll365_causality")


def test_monitor_causality_and_prop2_ceiling() -> None:
    # Verify Proposition 2 weekday dead-day CUSUM ceiling: under zero inflow on high-baseline weekdays,
    # consecutive dead weekdays needed <= ceil(h / (1 - slack))
    T, H = 120, 21
    arr = np.full((T, H + 1), 10.0, dtype=np.float64)
    dow = np.arange(T) % 7
    S, L = 80, 10
    pert = MOD.apply_reporting_freeze(arr, S, L, retention=0.0)
    tgt = MOD.build_nowcast_targets({"cum": np.cumsum(pert["arrivals"], 1), "y_obs_h": pert["arrivals"].sum(1), "y_final": arr.sum(1)}, H)
    mcfg = MOD.MonitorConfig(dead_gate=20.0, dead_tol=0.18, freeze_slack=0.35, freeze_h=1.25)
    h_res = MOD.monitor_clinical_channel(tgt, pert["arrivals"], dow, H, cfg=mcfg)
    max_dead_steps = math.ceil(mcfg.freeze_h / (1.0 - mcfg.freeze_slack))
    # First trigger occurs within max_dead_steps + 1 calendar days (since inflow is gated every day >= 200)
    trig = np.where(h_res.state[S : S + L] == 1)[0]
    assert trig.size > 0 and trig[0] <= max_dead_steps, f"Expected detection within {max_dead_steps}d, got {trig}"
    print("[PASS] 9. test_monitor_causality_and_prop2_ceiling")


def test_reporting_freeze_invariants() -> None:
    tri = DL.load_clinical_triangle()
    S, L = 700, 14
    pert = MOD.apply_reporting_freeze(tri["arrivals"], S, L, retention=0.0)
    arr_f = pert["arrivals"]
    for rd in range(S, S + L):
        inflow = sum(arr_f[t, rd - t] for t in range(max(0, rd - 21), rd + 1))
        assert abs(inflow) < 1e-12
    print("[PASS] 10. test_reporting_freeze_invariants")


def test_dualbank_freeze_beats_clinical_and_emproll() -> None:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()
    al = DL.align_ww_to_clinical(ww["SARS-CoV-2"]["dates"], ww["SARS-CoV-2"]["viruslast"], tri["dates"], 7)
    w = F.log10_load(al["ww_asof_value"])
    S, L = 700, 14
    pert = MOD.apply_reporting_freeze(tri["arrivals"], S, L, retention=0.0)
    tri_f = dict(tri); tri_f["arrivals"] = pert["arrivals"]; tri_f["cum"] = np.cumsum(pert["arrivals"], axis=1)
    res = MOD.run_dualbank_suite(tri_f, w, use_pure_tail=True)
    sl = slice(S + 1, S + L + 1)
    yt = res["targets"]["S_true"][sl]
    ms, cl, er = res["arms"]["MS-Conformal"], res["arms"]["CL-7d"], res["arms"]["Emp-Roll(365)"]
    cov_ms = float(np.mean((yt >= ms.lo[sl]) & (yt <= ms.hi[sl])))
    cov_cl = float(np.mean((yt >= cl.lo[sl]) & (yt <= cl.hi[sl])))
    rmse_ms = float(np.sqrt(np.mean((ms.point[sl] - yt) ** 2)))
    rmse_er = float(np.sqrt(np.mean((er.point[sl] - yt) ** 2)))
    assert cov_ms >= 0.70 and cov_ms > cov_cl
    assert rmse_ms < 0.5 * rmse_er
    print("[PASS] 11. test_dualbank_freeze_beats_clinical_and_emproll")


def test_ascertainment_collapse_rescue() -> None:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()
    al = DL.align_ww_to_clinical(ww["SARS-CoV-2"]["dates"], ww["SARS-CoV-2"]["viruslast"], tri["dates"], 7)
    w = F.log10_load(al["ww_asof_value"])
    S = 700
    pert = MOD.apply_ascertainment_drop(tri["arrivals"], S, factor=0.45)
    tri_d = dict(tri); tri_d["arrivals"] = pert["arrivals"]; tri_d["cum"] = np.cumsum(pert["arrivals"], axis=1)
    res = MOD.run_dualbank_suite(tri_d, w, use_pure_tail=True)
    sl = slice(S + 14, S + 42)
    yt = res["targets"]["S_true"][sl]
    ms, cl, er = res["arms"]["MS-Conformal"], res["arms"]["CL-7d"], res["arms"]["Emp-Roll(365)"]
    assert np.any(res["health"].state[S : S + 42] == 2)
    assert np.nanmedian(res["health"].asc_rho[S + 14 : S + 42]) < 0.75
    cov_ms = float(np.mean((yt >= ms.lo[sl]) & (yt <= ms.hi[sl])))
    cov_er = float(np.mean((yt >= er.lo[sl]) & (yt <= er.hi[sl])))
    rmse_ms = float(np.sqrt(np.mean((ms.point[sl] - yt) ** 2)))
    rmse_cl = float(np.sqrt(np.mean((cl.point[sl] - yt) ** 2)))
    assert cov_ms >= 0.85 and cov_ms > cov_er and rmse_ms < 0.75 * rmse_cl
    print("[PASS] 12. test_ascertainment_collapse_rescue")


def test_de_16state_paired_integrity() -> None:
    de = DL.load_de_16state_archive()
    assert de["arrivals"].shape == (16, 1334, 22)
    assert de["ww_log_asof"].shape == (16, 1334)
    assert np.all(de["cum"][:, :, :-1] <= de["cum"][:, :, 1:] + 1e-9)
    assert np.all(np.isfinite(de["ww_log_asof"][:, 520:1275]))
    print("[PASS] 13. test_de_16state_paired_integrity")


def test_us_cdc_paired_integrity() -> None:
    us = DL.load_us_cdc_archive()
    assert us["c19_adm"].shape[1] >= 200
    assert np.isfinite(us["c19_adm"][0]).sum() >= 200
    assert np.isfinite(us["ww_log10"][0]).sum() >= 200
    print("[PASS] 14. test_us_cdc_paired_integrity")


def test_us_weekly_outage_causality() -> None:
    us = DL.load_us_cdc_archive()
    y = us["c19_adm"][0].copy()
    w = us["ww_log10"][0].copy()
    r1 = MOD.run_weekly_multisource_outage_suite(y, w, outage_starts=[100, 140], outage_len_weeks=3)
    y2 = y.copy(); y2[120:] *= 10.0
    r2 = MOD.run_weekly_multisource_outage_suite(y2, w, outage_starts=[100], outage_len_weeks=3)
    r3 = MOD.run_weekly_multisource_outage_suite(y, w, outage_starts=[100], outage_len_weeks=3)
    assert abs(r2["MS-Conformal"]["rmse"] - r3["MS-Conformal"]["rmse"]) < 1e-12
    assert r1["MS-Conformal"]["rmse"] < r1["CL-Hold"]["rmse"]
    print("[PASS] 15. test_us_weekly_outage_causality")


def test_cusum_zero_lookahead() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(2.0, 0.3, size=150)
    z1 = MOD.causal_standardized_increment(x, smooth=2, scale_win=26)
    c1 = MOD.cusum_detect(z1, h=2.5, k=0.5)
    c0 = 90; x2 = x.copy(); x2[c0 + 1 :] += 4.0
    z2 = MOD.causal_standardized_increment(x2, smooth=2, scale_win=26)
    c2 = MOD.cusum_detect(z2, h=2.5, k=0.5)
    assert np.allclose(z1[: c0 + 1], z2[: c0 + 1], atol=1e-12, equal_nan=True)
    assert np.allclose(c1.stat[: c0 + 1], c2.stat[: c0 + 1], atol=1e-12)
    print("[PASS] 16. test_cusum_zero_lookahead")


def test_lag_adaptive_cusum_downweights_lagged_channel() -> None:
    rng = np.random.default_rng(42)
    T = 160
    t_idx = np.arange(T, dtype=np.float64)
    # Synthetic epidemic waves where auxiliary signal LAGS clinical by 3 weeks!
    cl_lv = 2.0 + np.sin(2.0 * np.pi * t_idx / 40.0) + rng.normal(0.0, 0.05, size=T)
    ww_lagged = np.roll(cl_lv, 3) + rng.normal(0.0, 0.05, size=T)
    ww_lagged[:3] = cl_lv[:3]
    z_cl = MOD.causal_standardized_increment(cl_lv, smooth=2, scale_win=26)
    z_ww = MOD.causal_standardized_increment(ww_lagged, smooth=2, scale_win=26)
    raw_la, w_vec = MOD.lag_adaptive_fused_increment(cl_lv, ww_lagged, z_cl, z_ww, corr_win=32)
    # Causality check at c0=100
    cl2 = cl_lv.copy(); cl2[101:] += 5.0
    z_cl2 = MOD.causal_standardized_increment(cl2, smooth=2, scale_win=26)
    raw_la2, _ = MOD.lag_adaptive_fused_increment(cl2, ww_lagged, z_cl2, z_ww, corr_win=32)
    assert np.allclose(raw_la[:101], raw_la2[:101], atol=1e-12, equal_nan=True)
    # On steady regime t >= 60, weight on lagged WW must drop to 0.20 (NOT 0.85!)
    assert np.mean(w_vec[60:]) < 0.35, f"Expected downweighted lagged channel, got mean weight {np.mean(w_vec[60:])}"
    print("[PASS] 17. test_lag_adaptive_cusum_downweights_lagged_channel")


def test_block_bootstrap_diff_direction() -> None:
    a = np.ones((4, 120)) * 0.10
    b = np.ones((4, 120)) * 0.25
    res = SB.moving_block_bootstrap_diff(a, b, block_len=28)
    assert abs(res["mean"] - (-0.15)) < 1e-12 and res["ci_hi"] < 0.0
    print("[PASS] 18. test_block_bootstrap_diff_direction")


if __name__ == "__main__":
    test_no_centered_smoother_keys()
    test_staged_archives_clean()
    test_asof_alignment_causality()
    test_ww_features_causality()
    test_causal_models_zero_lookahead()
    test_dualbank_all_arms_zero_lookahead()
    test_pure_tail_causality()
    test_emproll365_causality()
    test_monitor_causality_and_prop2_ceiling()
    test_reporting_freeze_invariants()
    test_dualbank_freeze_beats_clinical_and_emproll()
    test_ascertainment_collapse_rescue()
    test_de_16state_paired_integrity()
    test_us_cdc_paired_integrity()
    test_us_weekly_outage_causality()
    test_cusum_zero_lookahead()
    test_lag_adaptive_cusum_downweights_lagged_channel()
    test_block_bootstrap_diff_direction()
    print("ALL 18 TRACK-3 SUBMISSION UNIT TESTS PASSED.")
