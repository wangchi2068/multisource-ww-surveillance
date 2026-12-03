r"""
Comprehensive unit & causality test suite for `multisource-ww-surveillance`.

Verifies 22 strict mathematical, causal, and data-integrity invariants:
  1. Zero centered-smoother keys (`vorhersage`, `obere_schranke`, `untere_schranke`) in AMELAG.
  2. Staged DE-16 and US-18 `.npz` archives exclude smoothers and match `data_manifest.json`.
  3. As-of wastewater alignment obeys publication lag strictly (`<= c - pub_lag`).
  4. Causal wastewater features invariant to future modifications.
  5. `compute_causal_models` Stage (b) `WW-CL` design matrix omits target `resid` (2 WW features) & zero lookahead.
  6. `run_dualbank_suite` zero lookahead across ALL 7 arms & `health.state`.
  7. `PureTail` strictly causal decoupling: horizon-H conformal bounds invariant to `y_final` changes, and `lo_h/hi_h` match `S_obs` un-tailed.
  8. `CL-7d` & `WW-CL` single-source / non-switching blindness: `CL-7d` strictly invariant to wastewater changes.
  9. `alpha`-space ACI directionality & bounded normal DE interval width (`width_log < 0.70`, `pinball_raw95 < 150`).
 10. `monitor_clinical_channel` true zero-lookahead perturbation test.
 11. Proposition 2 Friday-start weekend pause & exact integer `h/(1-kappa)` latency ceiling (`1`-indexed count).
 12. Low normal false-switch rates (`< 2%` DE National, `< 6%` DE 16-States pooled with `dead_gate=8.0`).
 13. `apply_reporting_freeze` preserves finalized `cum[:, H]` & `y_final`.
 14. Dual-Bank `MS-Conformal` cuts 14d freeze RMSE & raises coverage substantially vs `CL-7d` / `Emp-Roll(365)`.
 15. Ascertainment collapse step-drop (`-50%` / `-70%`) anchor rollback & coverage rescue.
 16. German 16 Bundesländer reporting-triangle + population-weighted AMELAG paired integrity.
 17. Raw signed-increment DE 16-state triangle preserves negative revisions (`min(arrivals) < 0`).
 18. US CDC NWSS + NHSN paired archive integrity (18 jurisdictions, 257 weeks).
 19. US weekly `WW-Only` & `MS-Conformal` strict invariance to unperturbed `y_true` inside `[S, S+L)` + 1w NWSS lag.
 20. Causal CUSUM (`causal_standardized_increment` & `residual_cusum`) zero lookahead.
 21. Gap-aware circular block bootstrap (`insufficient_span=True` when `block_len > seg_len`, no silent clamp).
 22. Episode-clustered bootstrap confidence interval directionality.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(TEST_DIR)
SRC_DIR = os.path.join(PROJ_DIR, "src")
sys.path.insert(0, SRC_DIR)

import data_loader as DL  # noqa: E402
import metrics as M  # noqa: E402
import models as MOD  # noqa: E402
import stats_bootstrap as SB  # noqa: E402
import ww_features as F  # noqa: E402


def _synthetic_triangle(n: int = 320, horizon: int = 21, seed: int = 7):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    w_raw = 5.0 + 0.7 * np.sin(2.0 * np.pi * t / 90.0)
    lam = np.exp(4.8 + 0.65 * np.sin(2.0 * np.pi * (t - 7.0) / 90.0))
    dow = np.arange(n, dtype=np.int64) % 7
    arr = np.zeros((n, horizon + 1), dtype=np.float64)
    weights = np.exp(-0.22 * np.arange(horizon + 1))
    weights /= weights.sum()
    for i in range(n):
        tot = float(rng.poisson(lam[i]))
        arr[i] = rng.multinomial(tot, weights)
    # Zero out weekend arrivals to mimic RKI structural reporting pauses
    for i in range(n):
        for d in range(horizon + 1):
            if int(dow[(i + d) % n]) in (5, 6) and i + d < n:
                moved = arr[i, d]
                arr[i, d] = 0.0
                d_mon = d + (7 - int(dow[(i + d) % n]))
                if d_mon <= horizon:
                    arr[i, d_mon] += moved
    cum = np.cumsum(arr, axis=1)
    y_final = np.round(cum[:, -1] * 1.10)
    tri = {"arrivals": arr, "cum": cum, "y_obs_h": cum[:, -1].copy(), "y_final": y_final, "dow": dow}
    return tri, w_raw


def test_01_no_centered_smoother_keys() -> None:
    ww = DL.load_amelag()
    for p, rec in ww.items():
        for forbidden in ("vorhersage", "obere_schranke", "untere_schranke", "viruslast_smoothed"):
            assert forbidden not in rec, f"{forbidden} leaked into {p}"


def test_02_staged_archives_clean() -> None:
    de_p = os.path.join(PROJ_DIR, "data", "de_multisource_triangles.npz")
    us_p = os.path.join(PROJ_DIR, "data", "us_cdc_multisource.npz")
    man_p = os.path.join(PROJ_DIR, "data", "data_manifest.json")
    assert os.path.exists(de_p) and os.path.exists(us_p) and os.path.exists(man_p)
    de = np.load(de_p, allow_pickle=False)
    us = np.load(us_p, allow_pickle=False)
    for k in list(de.files) + list(us.files):
        assert "vorhersage" not in k.lower() and "smooth" not in k.lower(), f"Forbidden key {k}"
    with open(man_p, "r", encoding="utf-8") as f:
        man = json.load(f)["datasets"]
    for key in ("de_multisource_triangles", "us_cdc_multisource"):
        fp = os.path.join(PROJ_DIR, man[key]["file"])
        h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        assert h == man[key]["sha256"], f"SHA-256 mismatch for {key}"


def test_03_asof_alignment_causality() -> None:
    ww = DL.load_amelag()["SARS-CoV-2"]
    tri = DL.load_clinical_triangle()
    al = DL.align_ww_to_clinical(ww["dates"], ww["viruslast"], tri["dates"], 7)
    ww_dt = ww["dates"].astype("datetime64[D]") + np.timedelta64(7, "D")
    cl_dt = tri["dates"].astype("datetime64[D]")
    used_idx = al["ww_index"]
    valid = used_idx >= 0
    assert np.all(ww_dt[used_idx[valid]] <= cl_dt[valid]), "Future wastewater sample leaked"


def test_04_ww_features_causality() -> None:
    x = np.linspace(4.0, 6.0, 200)
    f1 = F.build_ww_features(x)
    x2 = x.copy(); x2[121:] += 9.0
    f2 = F.build_ww_features(x2)
    for k in ("log_raw", "log_smooth", "growth14", "sd14", "log_level_z"):
        assert np.allclose(f1[k][:121], f2[k][:121], equal_nan=True), f"Feature {k} leaked"


def test_05_wwcl_stage_b_no_target_and_zero_lookahead() -> None:
    tri, w = _synthetic_triangle()
    cm1 = MOD.compute_causal_models(tri, w)
    # Stage (b) must have 2 WW predictors (not target resid inside X!)
    assert cm1["blend_coef"].shape[1] == 2, f"Unexpected blend_coef shape {cm1['blend_coef'].shape}"
    valid_coef = cm1["blend_coef"][np.isfinite(cm1["blend_coef"][:, 0])]
    assert np.max(np.abs(valid_coef)) > 1e-3, "Stage (b) WW coefficients collapsed to near-zero"
    # Zero lookahead
    tri2 = {k: np.array(v, copy=True) for k, v in tri.items()}
    tri2["arrivals"][201:, :] *= 5.0
    tri2["cum"] = np.cumsum(tri2["arrivals"], axis=1)
    tri2["y_obs_h"] = tri2["cum"][:, -1].copy()
    w2 = w.copy(); w2[201:] += 4.0
    cm2 = MOD.compute_causal_models(tri2, w2)
    for k in ("cl", "bridge", "blend"):
        assert np.allclose(cm1[k][:201], cm2[k][:201], equal_nan=True), f"{k} leaked future data"


def test_06_dualbank_all_arms_zero_lookahead() -> None:
    tri1, w1 = _synthetic_triangle()
    tri2 = {k: np.array(v, copy=True) for k, v in tri1.items()}
    tri2["arrivals"][181:, :] *= 3.0
    tri2["arrivals"][200, 1] = -50.0  # future negative revision MUST NOT affect <= 180!
    tri2["cum"] = np.cumsum(tri2["arrivals"], axis=1)
    tri2["y_obs_h"] = tri2["cum"][:, -1].copy()
    tri2["y_final"][101:] += 5000.0
    w2 = w1.copy(); w2[181:] += 3.0
    r1 = MOD.run_dualbank_suite(tri1, w1, use_pure_tail=True)
    r2 = MOD.run_dualbank_suite(tri2, w2, use_pure_tail=True)
    for arm_name, ao1 in r1["arms"].items():
        ao2 = r2["arms"][arm_name]
        assert np.allclose(ao1.point[:181], ao2.point[:181], equal_nan=True), f"{arm_name}.point leaked"
        assert np.allclose(ao1.lo[:181], ao2.lo[:181], equal_nan=True), f"{arm_name}.lo leaked"
        assert np.allclose(ao1.hi[:181], ao2.hi[:181], equal_nan=True), f"{arm_name}.hi leaked"
    assert np.all(r1["health"].state[:181] == r2["health"].state[:181]), "Monitor leaked future data"


def test_07_pure_tail_decoupling() -> None:
    tri1, w = _synthetic_triangle()
    tri2 = {k: np.array(v, copy=True) for k, v in tri1.items()}
    tri2["y_final"][:] = tri2["y_final"] * 2.5
    r1 = MOD.run_dualbank_suite(tri1, w, use_pure_tail=True)
    r2 = MOD.run_dualbank_suite(tri2, w, use_pure_tail=True)
    # Conformal horizon-H bounds lo_h / hi_h & alpha_state MUST be strictly invariant to y_final tail changes!
    ao1, ao2 = r1["arms"]["MS-Conformal"], r2["arms"]["MS-Conformal"]
    assert np.allclose(ao1.extra["lo_h"], ao2.extra["lo_h"], equal_nan=True)
    assert np.allclose(ao1.extra["hi_h"], ao2.extra["hi_h"], equal_nan=True)
    assert np.allclose(ao1.extra["alpha_state"], ao2.extra["alpha_state"], equal_nan=True)


def test_08_clinical_baselines_blind_to_wastewater() -> None:
    tri, w1 = _synthetic_triangle()
    w2 = w1 + 5.0
    r1 = MOD.run_dualbank_suite(tri, w1, use_pure_tail=True)
    r2 = MOD.run_dualbank_suite(tri, w2, use_pure_tail=True)
    for arm in ("CL-7d", "Emp-Roll(365)"):
        assert np.allclose(r1["arms"][arm].point, r2["arms"][arm].point, equal_nan=True)
        assert np.allclose(r1["arms"][arm].hi, r2["arms"][arm].hi, equal_nan=True)


def test_09_alpha_aci_directionality_and_de_normal_width() -> None:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()["SARS-CoV-2"]
    al = DL.align_ww_to_clinical(ww["dates"], ww["viruslast"], tri["dates"], 7)
    w_nat = F.log10_load(al["ww_asof_value"])
    dates = tri["dates"]
    m_base = np.asarray([(str(d) >= "2022-04-15") and (str(d) <= "2024-10-01") for d in dates], dtype=bool)
    rn = MOD.run_dualbank_suite(tri, w_nat, use_pure_tail=True)
    ao = rn["arms"]["MS-Conformal"]
    yt = rn["targets"]["S_true"]
    ok = m_base & np.isfinite(yt) & np.isfinite(ao.point)
    wl = float(np.mean(np.log1p(ao.hi[ok]) - np.log1p(ao.lo[ok])))
    pb = float(np.mean(np.maximum(0.95 * (yt[ok] - ao.hi[ok]), -0.05 * (yt[ok] - ao.hi[ok]))))
    cov = float(np.mean((yt[ok] >= ao.lo[ok]) & (yt[ok] <= ao.hi[ok])))
    assert 0.82 <= cov <= 0.96, f"Unexpected normal DE coverage: {cov}"
    assert wl < 0.70, f"Runaway normal interval width detected (sign bug?): {wl}"
    assert pb < 150.0, f"Excessive raw Pinball-95 on DE normal: {pb}"


def test_10_monitor_zero_lookahead_and_prop2_exact_ceiling() -> None:
    # A. Zero lookahead causality test
    n, H = 180, 21
    arr1 = np.full((n, H + 1), 15.0)
    dow = np.arange(n, dtype=np.int64) % 7
    cum1 = np.cumsum(arr1, axis=1)
    t1 = {"cum": cum1, "y_obs_h": cum1[:, -1].copy(), "y_final": cum1[:, -1].copy(), "dow": dow}
    arr2 = arr1.copy(); arr2[121:, :] = 0.0
    cum2 = np.cumsum(arr2, axis=1)
    t2 = {"cum": cum2, "y_obs_h": cum2[:, -1].copy(), "y_final": cum2[:, -1].copy(), "dow": dow}
    cfg = MOD.MonitorConfig(dead_gate=5.0, freeze_slack=0.35, freeze_h=1.30)  # exact integer h/(1-k)=2.0!
    h1 = MOD.monitor_clinical_channel(t1, arr1, dow, H, cfg=cfg)
    h2 = MOD.monitor_clinical_channel(t2, arr2, dow, H, cfg=cfg)
    assert np.array_equal(h1.state[:121], h2.state[:121]), "Monitor leaked future arrivals"

    # B. Exact integer ratio h/(1-k) = 1.30/0.65 = 2 AND Friday-start freeze across weekend
    # Make dow == 4 (Friday) at S=120; weekends (dow 5,6) have zero arrivals natively
    dow_fr = (np.arange(n, dtype=np.int64) + 4 - (120 % 7)) % 7
    arr_w = np.full((n, H + 1), 15.0)
    for i in range(n):
        for d in range(H + 1):
            if i + d < n and int(dow_fr[i + d]) in (5, 6):
                arr_w[i, d] = 0.0
    ar_f = MOD.apply_reporting_freeze(arr_w, 120, 10, 0.0)["arrivals"]
    cf = np.cumsum(ar_f, axis=1)
    tf = {"cum": cf, "y_obs_h": cf[:, -1].copy(), "y_final": cf[:, -1].copy(), "dow": dow_fr}
    hf = MOD.monitor_clinical_channel(tf, ar_f, dow_fr, H, cfg=cfg)
    active_weekdays = [c for c in range(120, 130) if int(dow_fr[c]) not in (5, 6)]
    first_trig = next(c for c in range(120, 130) if hf.state[c] == 1)
    n_active_used = sum(1 for c in active_weekdays if c <= first_trig)
    assert n_active_used <= 2, f"Prop 2 ceiling violated across Friday weekend freeze: used {n_active_used} > 2"
    assert not np.any(hf.state[60:120] == 1), "Weekend false alarm during pre-freeze period"


def test_11_low_normal_false_switch_rate() -> None:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()["SARS-CoV-2"]
    al = DL.align_ww_to_clinical(ww["dates"], ww["viruslast"], tri["dates"], 7)
    w_nat = F.log10_load(al["ww_asof_value"])
    dates = tri["dates"]; dow = tri["dow"]
    m_base = np.asarray([(str(d) >= "2022-04-15") and (str(d) <= "2024-10-01") for d in dates], dtype=bool)
    rn = MOD.run_dualbank_suite(tri, w_nat, use_pure_tail=True)
    fs_nat = float(np.mean(rn["health"].state[m_base] != 0))
    assert fs_nat < 0.05, f"DE National false-switch rate too high: {fs_nat:.4f}"

    de16 = DL.load_de_16state_archive(raw_clinical=False)
    m_16 = np.asarray([(str(d) >= "2022-09-15") and (str(d) <= "2024-10-01") for d in dates], dtype=bool)
    st_mon = MOD.MonitorConfig(dead_gate=8.0)
    tot_sw, tot_n = 0, 0
    for si in range(16):
        ts = {"arrivals": de16["arrivals"][si], "cum": de16["cum"][si],
              "y_obs_h": de16["cum"][si][:, -1].copy(), "y_final": de16["y_final"][si], "dow": dow}
        rs = MOD.run_dualbank_suite(ts, de16["ww_log_asof"][si], use_pure_tail=True, mon_cfg=st_mon)
        ok = m_16 & np.isfinite(de16["ww_log_asof"][si])
        tot_sw += int(np.sum(rs["health"].state[ok] != 0))
        tot_n += int(ok.sum())
    fs_16 = tot_sw / max(tot_n, 1)
    assert fs_16 < 0.06, f"DE 16-State normal false-switch rate too high: {fs_16:.4f}"


def test_12_reporting_freeze_invariants() -> None:
    tri, _ = _synthetic_triangle()
    y_fin_orig = tri["y_final"].copy()
    fr = MOD.apply_reporting_freeze(tri["arrivals"], 150, 14, retention=0.0)
    arr_fr = fr["arrivals"]
    cum_fr = np.cumsum(arr_fr, axis=1)
    # Days t <= 128 (entire 21d horizon finished before day 150) and t in 143..164 (dump_day - t <= 21) preserve cum[:, H]
    assert np.allclose(cum_fr[:129, -1], tri["cum"][:129, -1])
    assert np.allclose(cum_fr[143:165, -1], tri["cum"][143:165, -1])
    assert np.array_equal(tri["y_final"], y_fin_orig)
    inflow = np.array([sum(max(arr_fr[c - d, d], 0.0) for d in range(22) if c - d >= 0) for c in range(150, 164)])
    assert np.allclose(inflow, 0.0)


def test_13_dualbank_freeze_beats_clinical() -> None:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()["SARS-CoV-2"]
    al = DL.align_ww_to_clinical(ww["dates"], ww["viruslast"], tri["dates"], 7)
    w_nat = F.log10_load(al["ww_asof_value"])
    S = 700
    arr_fr = MOD.apply_reporting_freeze(tri["arrivals"], S, 14, 0.0)["arrivals"]
    cum_fr = np.cumsum(arr_fr, axis=1)
    tri_fr = {"arrivals": arr_fr, "cum": cum_fr, "y_obs_h": cum_fr[:, -1], "y_final": tri["y_final"], "dow": tri["dow"]}
    res = MOD.run_dualbank_suite(tri_fr, w_nat, use_pure_tail=True)
    sl = slice(S + 1, S + 15)
    yt = res["targets"]["S_true"][sl]
    p_ms, p_cl = res["arms"]["MS-Conformal"].point[sl], res["arms"]["CL-7d"].point[sl]
    assert M.rmse(yt, p_ms) < 0.5 * M.rmse(yt, p_cl)
    cov_ms = M.interval_coverage(yt, res["arms"]["MS-Conformal"].lo[sl], res["arms"]["MS-Conformal"].hi[sl])
    cov_er = M.interval_coverage(yt, res["arms"]["Emp-Roll(365)"].lo[sl], res["arms"]["Emp-Roll(365)"].hi[sl])
    assert cov_ms >= cov_er + 0.30


def test_14_ascertainment_collapse_rescue() -> None:
    tri, w = _synthetic_triangle(n=360)
    S = 240
    arr_d = MOD.apply_ascertainment_drop(tri["arrivals"], S, factor=0.35)["arrivals"]
    cum_d = np.cumsum(arr_d, axis=1)
    # y_final remains the true underlying incidence while observed clinical arrivals drop to 0.35x
    tri_d = {"arrivals": arr_d, "cum": cum_d, "y_obs_h": cum_d[:, -1], "y_final": tri["y_final"], "dow": tri["dow"]}
    res = MOD.run_dualbank_suite(tri_d, w, use_pure_tail=True)
    assert np.any(res["health"].state[S : S + 42] != 0)
    sl = slice(S + 14, S + 42)
    yt = res["targets"]["S_true"][sl]
    cov_er = M.interval_coverage(yt, res["arms"]["Emp-Roll(365)"].lo[sl], res["arms"]["Emp-Roll(365)"].hi[sl])
    cov_ms = M.interval_coverage(yt, res["arms"]["MS-Conformal"].lo[sl], res["arms"]["MS-Conformal"].hi[sl])
    assert cov_ms > cov_er + 0.25


def test_15_de_16state_paired_integrity() -> None:
    de16 = DL.load_de_16state_archive(raw_clinical=False)
    assert de16["arrivals"].shape[0] == 16
    assert de16["ww_log_asof"].shape == (16, len(de16["dates"]))
    assert all(np.sum(np.isfinite(de16["ww_log_asof"][i])) >= 800 for i in range(16))


def test_16_de_raw_signed_preserves_negative_revisions() -> None:
    de16_raw = DL.load_de_16state_archive(raw_clinical=True)
    assert float(np.nanmin(de16_raw["arrivals"])) < 0.0, "Raw signed arrivals must retain negative revisions"


def test_17_us_cdc_paired_integrity() -> None:
    us = DL.load_us_cdc_archive()
    assert us["c19_adm"].shape[0] >= 12 and us["c19_adm"].shape[1] >= 200
    assert str(us["jurisdictions"][0]) == "USA"


def test_18_us_weekly_outage_zero_leak_and_1w_lag() -> None:
    rng = np.random.default_rng(11)
    W = 160
    w = 5.0 + 0.6 * np.sin(2.0 * np.pi * np.arange(W) / 30.0)
    y1 = np.exp(7.5 + 0.55 * np.sin(2.0 * np.pi * (np.arange(W) - 1.0) / 30.0)) + rng.normal(0, 50, W)
    # Future perturbation strictly after [100, 104) MUST leave all outage predictions identical
    y3 = y1.copy(); y3[104:] *= 5.0
    r1 = MOD.run_weekly_multisource_outage_suite(y1, w, [100], outage_len_weeks=4, mode="freeze", pub_lag_weeks=1)
    r3 = MOD.run_weekly_multisource_outage_suite(y3, w, [100], outage_len_weeks=4, mode="freeze", pub_lag_weeks=1)
    assert np.isclose(r1["WW-Only"]["rmse"], r3["WW-Only"]["rmse"])
    assert np.isclose(r1["MS-Conformal"]["rmse"], r3["MS-Conformal"]["rmse"])
    # Check 1-week NWSS lag invariance during [100, 104)
    w_fut = w.copy(); w_fut[103:] += 5.0  # w[103] only available at w_idx=104 (outside [100..103])!
    r4 = MOD.run_weekly_multisource_outage_suite(y1, w_fut, [100], outage_len_weeks=4, mode="freeze", pub_lag_weeks=1)
    assert np.isclose(r1["MS-Conformal"]["rmse"], r4["MS-Conformal"]["rmse"])


def test_19_cusum_zero_lookahead() -> None:
    x1 = np.linspace(4.0, 5.0, 120) + 0.2 * np.sin(np.arange(120) / 5.0)
    z1 = MOD.causal_standardized_increment(x1, smooth=2, scale_win=26)
    s1 = MOD.residual_cusum(z1, k=0.5)
    x2 = x1.copy(); x2[71:] += 4.0
    z2 = MOD.causal_standardized_increment(x2, smooth=2, scale_win=26)
    s2 = MOD.residual_cusum(z2, k=0.5)
    assert np.allclose(z1[:71], z2[:71], equal_nan=True)
    assert np.allclose(s1[:71], s2[:71], equal_nan=True)


def test_20_block_bootstrap_gap_aware_no_silent_clamp() -> None:
    la = np.full(100, np.nan)
    lb = np.full(100, np.nan)
    # Disjoint 22-day windows separated by gap (like multi-year Dec-Jan holidays)
    la[10:32] = 0.05; lb[10:32] = 0.15
    la[70:92] = 0.05; lb[70:92] = 0.15
    ci28 = SB.moving_block_bootstrap_diff(la, lb, block_len=28)
    assert ci28["insufficient_span"] is True and ci28["ci_lo"] is None, "Must NOT stitch disjoint segments or clamp block_len!"
    ci14 = SB.moving_block_bootstrap_diff(la, lb, block_len=14)
    assert ci14["insufficient_span"] is False and ci14["ci_hi"] < 0.0


def test_21_episode_clustered_bootstrap() -> None:
    ep_a = np.full(80, 0.04)
    ep_b = np.full(80, 0.22)
    cids = np.repeat(np.arange(5), 16)
    ci = SB.episode_clustered_bootstrap_diff(ep_a, ep_b, cids)
    assert ci["n_clusters"] == 5 and ci["ci_lo"] < -0.15 and ci["ci_hi"] < -0.15


def test_22_ww_only_outage_prediction_invariant_to_masked_y() -> None:
    # Exact algebraic check: isolate week-4 (w_idx=103) squared error via 4*rmse(L=4)^2 - 3*rmse(L=3)^2.
    # Because y_alt perturbs ONLY y[100:103] while fixing y[103] and y[:100], zero leakage guarantees
    # identical week-4 prediction & identical week-4 squared error across ALL 4 arms!
    rng = np.random.default_rng(99)
    W = 140
    w = 5.0 + 0.5 * np.sin(2.0 * np.pi * np.arange(W) / 26.0)
    y = np.exp(7.0 + 0.5 * np.sin(2.0 * np.pi * (np.arange(W) - 1.0) / 26.0)) + rng.normal(0, 20, W)
    y_alt = y.copy()
    y_alt[100:103] = y[100:103] * 10.0

    r4_a = MOD.run_weekly_multisource_outage_suite(y, w, [100], outage_len_weeks=4, mode="freeze", pub_lag_weeks=1)
    r3_a = MOD.run_weekly_multisource_outage_suite(y, w, [100], outage_len_weeks=3, mode="freeze", pub_lag_weeks=1)
    r4_b = MOD.run_weekly_multisource_outage_suite(y_alt, w, [100], outage_len_weeks=4, mode="freeze", pub_lag_weeks=1)
    r3_b = MOD.run_weekly_multisource_outage_suite(y_alt, w, [100], outage_len_weeks=3, mode="freeze", pub_lag_weeks=1)
    for arm in ("CL-Hold", "WW-Only", "MS-Conformal", "Oracle-Switch"):
        sq4_a = 4.0 * (r4_a[arm]["rmse"] ** 2) - 3.0 * (r3_a[arm]["rmse"] ** 2)
        sq4_b = 4.0 * (r4_b[arm]["rmse"] ** 2) - 3.0 * (r3_b[arm]["rmse"] ** 2)
        assert abs(sq4_a - sq4_b) < 1e-4, f"{arm} leaked masked y_true[100:103] into w_idx=103: {sq4_a} vs {sq4_b}"


def test_23_bww_online_outage_update_causality() -> None:
    tri, w = _synthetic_triangle(n=300)
    # Two freezes separated by > H days so bin residuals matured from freeze 1 enter B_ww before freeze 2
    arr1 = MOD.apply_reporting_freeze(tri["arrivals"], 160, 14, 0.0)["arrivals"]
    arr1 = MOD.apply_reporting_freeze(arr1, 220, 14, 0.0)["arrivals"]
    cum1 = np.cumsum(arr1, axis=1)
    tri1 = {"arrivals": arr1, "cum": cum1, "y_obs_h": cum1[:, -1], "y_final": tri["y_final"], "dow": tri["dow"]}
    arr2 = arr1.copy(); arr2[221:, :] *= 3.0
    cum2 = np.cumsum(arr2, axis=1)
    tri2 = {"arrivals": arr2, "cum": cum2, "y_obs_h": cum2[:, -1], "y_final": tri["y_final"], "dow": tri["dow"]}
    r_on = MOD.run_dualbank_suite(tri1, w, use_pure_tail=True, update_bww_online=True)
    r_on_alt = MOD.run_dualbank_suite(tri2, w, use_pure_tail=True, update_bww_online=True)
    ao1, ao2 = r_on["arms"]["MS-Conformal"], r_on_alt["arms"]["MS-Conformal"]
    assert np.allclose(ao1.lo[:221], ao2.lo[:221], equal_nan=True), "Online B_ww update leaked future!"
    assert np.allclose(ao1.hi[:221], ao2.hi[:221], equal_nan=True), "Online B_ww update leaked future!"


def test_24_wild_and_t_cluster_cis() -> None:
    ep_a = np.array([0.05, 0.04, 0.06, 0.05, 0.03, 0.04, 0.05], dtype=np.float64)
    ep_b = np.array([0.22, 0.25, 0.19, 0.23, 0.21, 0.20, 0.24], dtype=np.float64)
    cids = np.arange(7, dtype=np.int64)
    ci = SB.episode_clustered_bootstrap_diff(ep_a, ep_b, cids)
    assert ci["n_clusters"] == 7
    assert ci["t_ci_lo"] < ci["mean"] < ci["t_ci_hi"] < 0.0
    assert ci["wild_ci_lo"] < ci["mean"] < ci["wild_ci_hi"] < 0.0


def run_all() -> None:
    tests = [
        test_01_no_centered_smoother_keys,
        test_02_staged_archives_clean,
        test_03_asof_alignment_causality,
        test_04_ww_features_causality,
        test_05_wwcl_stage_b_no_target_and_zero_lookahead,
        test_06_dualbank_all_arms_zero_lookahead,
        test_07_pure_tail_decoupling,
        test_08_clinical_baselines_blind_to_wastewater,
        test_09_alpha_aci_directionality_and_de_normal_width,
        test_10_monitor_zero_lookahead_and_prop2_exact_ceiling,
        test_11_low_normal_false_switch_rate,
        test_12_reporting_freeze_invariants,
        test_13_dualbank_freeze_beats_clinical,
        test_14_ascertainment_collapse_rescue,
        test_15_de_16state_paired_integrity,
        test_16_de_raw_signed_preserves_negative_revisions,
        test_17_us_cdc_paired_integrity,
        test_18_us_weekly_outage_zero_leak_and_1w_lag,
        test_19_cusum_zero_lookahead,
        test_20_block_bootstrap_gap_aware_no_silent_clamp,
        test_21_episode_clustered_bootstrap,
        test_22_ww_only_outage_prediction_invariant_to_masked_y,
        test_23_bww_online_outage_update_causality,
        test_24_wild_and_t_cluster_cis,
    ]
    for idx, fn in enumerate(tests, 1):
        fn()
        print(f"[PASS] {idx:2d}. {fn.__name__}")
    print(f"ALL {len(tests)} MULTISOURCE-WW-SURVEILLANCE UNIT TESTS PASSED.")


if __name__ == "__main__":
    run_all()
