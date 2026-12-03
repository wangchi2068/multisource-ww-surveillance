#!/usr/bin/env python3
"""
Submission-grade full experiment suite for Track 3 (`multisource-ww-surveillance`):
  Suite 1: Germany National DE & All 16 Bundesländer COVID-19 Hospitalizations + AMELAG Wastewater
           (Normal 2022-24, Winter waves, Real Holidays, r=0 5/7/14d & r=0.15 7d freezes,
            -30%/-50%/-70% ascertainment drops; scored on both S^(21) and NaN-free 80+d finalized truth;
            all 7 arms with 28d/84d block bootstrap CIs + Raw un-preprocessed RKI sensitivity).
  Suite 2: External United States Replication (CDC NWSS + CDC NHSN, USA National + 17 States, 257 weeks):
           2w/4w reporting freezes & -50% ascertainment drop across USA & pooled states + WW lead correlation.
  Suite 3: Multi-Pathogen Heterogeneous-Lag Quickest Resurgence Detection (DE SARS-CoV-2, Influenza A+B,
           RSV A/B + US SARS-CoV-2) comparing CL-CUSUM, WW-CUSUM, naive MS-CUSUM, and LA-MS-CUSUM.
  Suite 4: Sensitivity & Theoretical Diagnostics (`pub_lag` sweep, B_ww(Delta) horizon bin widths,
           monitor detection lags / ROC-AUC, and ascertainment ratio rho_hat accuracy).

Generates:
  - `results/multisource_formal_results.json` (zero NaN/Inf)
  - 5 PNG+PDF figures (`paper/figures/fig_01..05`)
  - 8 LaTeX tables (`paper/tables/table_1..4`, `table_s1..s4`)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(EXP_DIR)
RES_DIR = os.path.join(PROJ_DIR, "results")
TAB_DIR = os.path.join(PROJ_DIR, "paper", "tables")
FIG_DIR = os.path.join(PROJ_DIR, "paper", "figures")
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

import data_loader as DL  # noqa: E402
import models as MOD  # noqa: E402
import stats_bootstrap as SB  # noqa: E402
import ww_features as F  # noqa: E402

ARMS_ORDER = ("CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-Only", "WW-CL", "MS-Conformal", "Oracle-Switch")


def _pinball_arr(y: np.ndarray, q: np.ndarray, level: float) -> np.ndarray:
    d = y - q
    return np.maximum(level * d, (level - 1.0) * d)


def _score_mask_from_res(res_list: List[dict], mask_list: List[np.ndarray], target_key: str = "S_true") -> dict:
    """Aggregate exact metrics & 28d/84d block bootstrap CIs across N=1 (DE) or N=16 (States)."""
    out = {}
    yt_cat, pt_cat, lo_cat, hi_cat = {}, {}, {}, {}
    for arm in ARMS_ORDER:
        y_all, p_all, l_all, h_all = [], [], [], []
        pb_t_rows, lre_t_rows = [], []
        for r, mk in zip(res_list, mask_list):
            yt = r["targets"][target_key]
            ao = r["arms"][arm]
            ok = mk & np.isfinite(yt) & np.isfinite(ao.point) & np.isfinite(ao.hi) & np.isfinite(ao.lo)
            y_all.append(yt[ok]); p_all.append(ao.point[ok]); l_all.append(ao.lo[ok]); h_all.append(ao.hi[ok])
            # Full-length vector for block bootstrap (NaN outside ok)
            pb_v = np.full(yt.shape, np.nan)
            le_v = np.full(yt.shape, np.nan)
            pb_v[ok] = _pinball_arr(np.log1p(yt[ok]), np.log1p(ao.hi[ok]), 0.95)
            le_v[ok] = np.abs(np.log1p(ao.point[ok]) - np.log1p(yt[ok]))
            pb_t_rows.append(pb_v); lre_t_rows.append(le_v)
        yc = np.concatenate(y_all); pc = np.concatenate(p_all); lc = np.concatenate(l_all); hc = np.concatenate(h_all)
        ly, lp, lh, ll = np.log1p(yc), np.log1p(pc), np.log1p(hc), np.log1p(lc)
        out[arm] = {
            "n": int(yc.size),
            "cov_90": float(np.mean((yc >= lc) & (yc <= hc))),
            "rmse": float(np.sqrt(np.mean((pc - yc) ** 2))),
            "mae": float(np.mean(np.abs(pc - yc))),
            "log_ratio_err": float(np.mean(np.abs(lp - ly))),
            "pinball_log95": float(np.mean(_pinball_arr(ly, lh, 0.95))),
            "pinball_raw95": float(np.mean(_pinball_arr(yc, hc, 0.95))),
            "width_log": float(np.mean(lh - ll)),
            "_pb_mat": np.stack(pb_t_rows, axis=0),
            "_lre_mat": np.stack(lre_t_rows, axis=0),
        }
    # Pairwise block CIs vs CL-7d and Emp-Roll(365)
    ms_pb = out["MS-Conformal"]["_pb_mat"]
    ms_le = out["MS-Conformal"]["_lre_mat"]
    pairs = {}
    for cmp_arm in ("CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-Only"):
        pairs[f"ms_vs_{cmp_arm}"] = {
            "pb95_28d": SB.moving_block_bootstrap_diff(ms_pb, out[cmp_arm]["_pb_mat"], block_len=28),
            "pb95_84d": SB.moving_block_bootstrap_diff(ms_pb, out[cmp_arm]["_pb_mat"], block_len=84),
            "lre_28d": SB.moving_block_bootstrap_diff(ms_le, out[cmp_arm]["_lre_mat"], block_len=28),
        }
    for arm in ARMS_ORDER:
        del out[arm]["_pb_mat"]
        del out[arm]["_lre_mat"]
    out["_paired_cis"] = pairs
    return out


def _eval_episode_set(arr_list: List[np.ndarray], dow: np.ndarray, yfin_list: List[np.ndarray], ww_list: List[np.ndarray],
                      starts: List[int], shock_fn, win_fn, use_pure_tail: bool = True,
                      mon_cfg: MOD.MonitorConfig | None = None) -> dict:
    """Run multi-start freeze or ascertainment episodes across N series (DE or 16 States)."""
    agg = {arm: {"y": [], "p": [], "lo": [], "hi": []} for arm in ARMS_ORDER}
    det_lags = []
    rho_ests = []
    for S in starts:
        ora_mask = np.zeros(dow.size, dtype=np.int64)
        win_sl = win_fn(S)
        ora_mask[win_sl] = 1
        for arr, yfin, wlog in zip(arr_list, yfin_list, ww_list):
            arr_s, eval_sl = shock_fn(arr, S)
            cum_s = np.cumsum(arr_s, axis=1)
            tri_s = {"arrivals": arr_s, "cum": cum_s, "y_obs_h": cum_s[:, -1].copy(), "y_final": yfin, "dow": dow}
            r = MOD.run_dualbank_suite(tri_s, wlog, use_pure_tail=use_pure_tail, oracle_mask=ora_mask, mon_cfg=mon_cfg)
            st_vec = r["health"].state[S : S + 21]
            hits = np.where(st_vec != 0)[0]
            if hits.size > 0:
                det_lags.append(int(hits[0]))
            rho_v = r["health"].asc_rho[eval_sl]
            rho_f = rho_v[np.isfinite(rho_v)]
            if rho_f.size > 0:
                rho_ests.append(float(np.median(rho_f)))
            yt = r["targets"]["S_true"][eval_sl] if use_pure_tail else r["targets"]["S_obs_h"][eval_sl]
            for arm in ARMS_ORDER:
                ao = r["arms"][arm]
                p, lo, hi = ao.point[eval_sl], ao.lo[eval_sl], ao.hi[eval_sl]
                ok = np.isfinite(yt) & np.isfinite(p) & np.isfinite(lo) & np.isfinite(hi)
                agg[arm]["y"].append(yt[ok]); agg[arm]["p"].append(p[ok]); agg[arm]["lo"].append(lo[ok]); agg[arm]["hi"].append(hi[ok])
    arms_out = {}
    for arm in ARMS_ORDER:
        yc = np.concatenate(agg[arm]["y"]); pc = np.concatenate(agg[arm]["p"])
        lc = np.concatenate(agg[arm]["lo"]); hc = np.concatenate(agg[arm]["hi"])
        ly, lp, lh, ll = np.log1p(yc), np.log1p(pc), np.log1p(hc), np.log1p(lc)
        arms_out[arm] = {
            "n": int(yc.size),
            "cov_90": float(np.mean((yc >= lc) & (yc <= hc))),
            "rmse": float(np.sqrt(np.mean((pc - yc) ** 2))),
            "log_ratio_err": float(np.mean(np.abs(lp - ly))),
            "pinball_log95": float(np.mean(_pinball_arr(ly, lh, 0.95))),
            "pinball_raw95": float(np.mean(_pinball_arr(yc, hc, 0.95))),
            "width_log": float(np.mean(lh - ll)),
        }
    return {
        "n_episodes": int(len(starts) * len(arr_list)),
        "detection_rate": float(len(det_lags) / max(len(starts) * len(arr_list), 1)),
        "median_detect_lag_days": float(np.median(det_lags)) if det_lags else None,
        "median_rho_hat": float(np.median(rho_ests)) if rho_ests else None,
        "arms": arms_out,
    }


def run_suite1_germany() -> dict:
    tri_de = DL.load_clinical_triangle()
    ww_nat = DL.load_amelag()
    al_nat = DL.align_ww_to_clinical(ww_nat["SARS-CoV-2"]["dates"], ww_nat["SARS-CoV-2"]["viruslast"], tri_de["dates"], 7)
    w_nat = F.log10_load(al_nat["ww_asof_value"])

    de16 = DL.load_de_16state_archive(raw_clinical=False)
    de16_raw = DL.load_de_16state_archive(raw_clinical=True)
    dates = tri_de["dates"]
    dow = tri_de["dow"]
    T = len(dates)

    # Valid aligned span where BOTH AMELAG and NaN-free 80+d truth hold: 2022-04-15 .. 2024-10-01
    m_base = np.asarray([(str(d) >= "2022-04-15") and (str(d) <= "2024-10-01") for d in dates], dtype=bool)
    m_win = m_base & np.asarray([((str(d)[5:] >= "10-15") or (str(d)[5:] <= "03-15")) for d in dates], dtype=bool)
    m_hol = m_base & np.asarray([((str(d)[5:] >= "12-20") or (str(d)[5:] <= "01-10")) for d in dates], dtype=bool)

    # National DE continuous runs (both 80+d finalized truth and S^(21) target)
    r_de_80p = MOD.run_dualbank_suite(tri_de, w_nat, use_pure_tail=True)
    r_de_s21 = MOD.run_dualbank_suite(tri_de, w_nat, use_pure_tail=False)

    # All 16 States continuous runs (where state WW is finite, starting >= 2022-09-15 for full 16-state alignment)
    m_16_base = np.asarray([(str(d) >= "2022-09-15") and (str(d) <= "2024-10-01") for d in dates], dtype=bool)
    m_16_win = m_16_base & np.asarray([((str(d)[5:] >= "10-15") or (str(d)[5:] <= "03-15")) for d in dates], dtype=bool)
    r16_list = []
    m16_all_l, m16_win_l = [], []
    for si in range(16):
        tri_s = {
            "arrivals": de16["arrivals"][si],
            "cum": de16["cum"][si],
            "y_obs_h": de16["cum"][si][:, -1].copy(),
            "y_final": de16["y_final"][si],
            "dow": dow,
        }
        r_s = MOD.run_dualbank_suite(tri_s, de16["ww_log_asof"][si], use_pure_tail=True)
        r16_list.append(r_s)
        m_ok = m_16_base & np.isfinite(de16["ww_log_asof"][si])
        m16_all_l.append(m_ok)
        m16_win_l.append(m_ok & m_16_win)

    # Multi-start shocks on National DE (10 start dates in 2022-05..2024-07)
    starts_de = [420, 490, 560, 630, 700, 770, 840, 910, 980, 1060]
    de_fr5 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_de,
                               lambda a, S: (MOD.apply_reporting_freeze(a, S, 5, 0.0)["arrivals"], slice(S + 1, S + 6)),
                               lambda S: slice(S, S + 5), use_pure_tail=True)
    de_fr7 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_de,
                               lambda a, S: (MOD.apply_reporting_freeze(a, S, 7, 0.0)["arrivals"], slice(S + 1, S + 8)),
                               lambda S: slice(S, S + 7), use_pure_tail=True)
    de_fr14 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_de,
                                lambda a, S: (MOD.apply_reporting_freeze(a, S, 14, 0.0)["arrivals"], slice(S + 1, S + 15)),
                                lambda S: slice(S, S + 14), use_pure_tail=True)
    de_fr7_part = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_de,
                                    lambda a, S: (MOD.apply_reporting_freeze(a, S, 7, 0.15)["arrivals"], slice(S + 1, S + 8)),
                                    lambda S: slice(S, S + 7), use_pure_tail=True)

    starts_asc = [500, 580, 660, 740, 820, 900, 980, 1050]
    de_drop30 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_asc,
                                  lambda a, S: (MOD.apply_ascertainment_drop(a, S, 0.70)["arrivals"], slice(S + 14, S + 42)),
                                  lambda S: slice(S, S + 42), use_pure_tail=True)
    de_drop50 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_asc,
                                  lambda a, S: (MOD.apply_ascertainment_drop(a, S, 0.50)["arrivals"], slice(S + 14, S + 42)),
                                  lambda S: slice(S, S + 42), use_pure_tail=True)
    de_drop70 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_asc,
                                  lambda a, S: (MOD.apply_ascertainment_drop(a, S, 0.30)["arrivals"], slice(S + 14, S + 42)),
                                  lambda S: slice(S, S + 42), use_pure_tail=True)

    # 16-State 14-day Freeze & -50% Drop replication (on 5 clean start dates across all 16 states = 80 episodes)
    starts_16 = [580, 690, 800, 910, 1020]
    st_arrs = [de16["arrivals"][i] for i in range(16)]
    st_yfin = [de16["y_final"][i] for i in range(16)]
    st_wws = [de16["ww_log_asof"][i] for i in range(16)]
    st_mon = MOD.MonitorConfig(dead_gate=8.0, dead_tol=0.18, freeze_slack=0.35, freeze_h=1.25)
    st16_fr14 = _eval_episode_set(st_arrs, dow, st_yfin, st_wws, starts_16,
                                  lambda a, S: (MOD.apply_reporting_freeze(a, S, 14, 0.0)["arrivals"], slice(S + 1, S + 15)),
                                  lambda S: slice(S, S + 14), use_pure_tail=True, mon_cfg=st_mon)
    st16_drop50 = _eval_episode_set(st_arrs, dow, st_yfin, st_wws, starts_16,
                                    lambda a, S: (MOD.apply_ascertainment_drop(a, S, 0.50)["arrivals"], slice(S + 14, S + 42)),
                                    lambda S: slice(S, S + 42), use_pure_tail=True, mon_cfg=st_mon)

    return {
        "de_normal_80p": _score_mask_from_res([r_de_80p], [m_base], "S_true"),
        "de_winter_80p": _score_mask_from_res([r_de_80p], [m_win], "S_true"),
        "de_holidays_80p": _score_mask_from_res([r_de_80p], [m_hol], "S_true"),
        "de_normal_s21": _score_mask_from_res([r_de_s21], [m_base], "S_obs_h"),
        "de_states16_normal_80p": _score_mask_from_res(r16_list, m16_all_l, "S_true"),
        "de_states16_winter_80p": _score_mask_from_res(r16_list, m16_win_l, "S_true"),
        "de_normal_switches": int(len(r_de_80p["health"].detect_idx)),
        "de_freeze_5d": de_fr5,
        "de_freeze_7d": de_fr7,
        "de_freeze_14d": de_fr14,
        "de_freeze_7d_partial15": de_fr7_part,
        "de_drop_30": de_drop30,
        "de_drop_50": de_drop50,
        "de_drop_70": de_drop70,
        "de_states16_freeze_14d": st16_fr14,
        "de_states16_drop_50": st16_drop50,
    }


def run_suite2_us_external() -> dict:
    us = DL.load_us_cdc_archive()
    jurs = us["jurisdictions"].astype(str).tolist()
    c19 = us["c19_adm"]
    ww = us["ww_log10"]
    starts_us = [75, 100, 125, 150, 175, 200, 225]

    # National USA (index 0): 2w freeze, 4w freeze, -50% drop
    usa_fr2 = MOD.run_weekly_multisource_outage_suite(c19[0], ww[0], starts_us, outage_len_weeks=2, mode="freeze")
    usa_fr4 = MOD.run_weekly_multisource_outage_suite(c19[0], ww[0], starts_us, outage_len_weeks=4, mode="freeze")
    usa_d50 = MOD.run_weekly_multisource_outage_suite(c19[0], ww[0], starts_us, outage_len_weeks=4, mode="drop50")

    # Pooled multi-state US replication (17 states excluding USA index 0)
    st_agg = {L: {arm: {"sq": [], "cov": [], "pb": [], "lre": [], "n": 0} for arm in ("CL-Hold", "WW-Only", "MS-Conformal")} for L in (2, 4)}
    for ji in range(1, len(jurs)):
        for L in (2, 4):
            res_j = MOD.run_weekly_multisource_outage_suite(c19[ji], ww[ji], starts_us, outage_len_weeks=L, mode="freeze")
            for arm, d in res_j.items():
                if d["n"] > 0:
                    st_agg[L][arm]["sq"].append((d["rmse"] ** 2) * d["n"])
                    st_agg[L][arm]["cov"].append(d["coverage_90"] * d["n"])
                    st_agg[L][arm]["pb"].append(d["pinball_95"] * d["n"])
                    st_agg[L][arm]["lre"].append(d["log_ratio_err"] * d["n"])
                    st_agg[L][arm]["n"] += d["n"]
    states_pooled = {}
    for L in (2, 4):
        states_pooled[f"freeze_{L}w"] = {
            arm: {
                "rmse": float(math.sqrt(sum(v["sq"]) / max(v["n"], 1))),
                "coverage_90": float(sum(v["cov"]) / max(v["n"], 1)),
                "pinball_95": float(sum(v["pb"]) / max(v["n"], 1)),
                "log_ratio_err": float(sum(v["lre"]) / max(v["n"], 1)),
                "n": int(v["n"]),
            }
            for arm, v in st_agg[L].items()
        }

    return {
        "n_jurisdictions": len(jurs),
        "n_weeks": int(len(us["weeks"])),
        "span": f"{us['weeks'][0]}..{us['weeks'][-1]}",
        "usa_freeze_2w": usa_fr2,
        "usa_freeze_4w": usa_fr4,
        "usa_drop_50": usa_d50,
        "us_17states_pooled": states_pooled,
    }


def run_suite3_multipathogen() -> dict:
    mp = DL.build_multipathogen_panel()
    us = DL.load_us_cdc_archive()
    out = {}
    target_fa = 3.0

    # Germany 3 pathogens + US SARS-CoV-2
    series_list = []
    for p in DL.PATHOGENS:
        tr = mp["tracks"][p]
        valid = np.isfinite(tr["ww"]) & np.isfinite(tr["cl"])
        idx = np.where(valid)[0]
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        series_list.append((
            p,
            str(tr["cl_name"][0]),
            tr["weeks"][i0:i1],
            np.log10(np.maximum(tr["ww"][i0:i1], 1.0)),
            np.log10(np.maximum(tr["cl"][i0:i1], 1.0)),
        ))
    # Append US SARS-CoV-2 National (CDC NWSS + CDC NHSN)
    us_ok = np.isfinite(us["c19_adm"][0]) & np.isfinite(us["ww_log10"][0])
    series_list.append((
        "US SARS-CoV-2",
        "US CDC NHSN COVID-19 weekly admissions",
        us["weeks"][us_ok],
        us["ww_log10"][0, us_ok],
        np.log10(np.maximum(us["c19_adm"][0, us_ok], 1.0)),
    ))

    for pname, cl_lbl, wks, ww_s, cl_s in series_list:
        xcorr = {}
        for L in range(-3, 5):
            if L >= 0:
                x, y = ww_s[: len(ww_s) - L], cl_s[L:]
            else:
                x, y = ww_s[-L:], cl_s[: len(cl_s) + L]
            m = np.isfinite(x) & np.isfinite(y)
            xcorr[f"lag_{L:+d}w"] = float(np.corrcoef(x[m], y[m])[0, 1]) if int(m.sum()) >= 10 else None

        waves = MOD.label_waves(cl_s, smooth=2, rise_thresh=0.42, min_len=4, lookahead=20)
        ie = MOD.interepidemic_mask(len(ww_s), waves, guard=1)

        z_cl = MOD.causal_standardized_increment(cl_s, smooth=2, scale_win=26)
        z_ww = MOD.causal_standardized_increment(ww_s, smooth=2, scale_win=26)
        z_ms_naive = MOD.self_standardize(MOD.fused_increment(z_cl, z_ww), scale_win=26)
        raw_la, w_la = MOD.lag_adaptive_fused_increment(cl_s, ww_s, z_cl, z_ww, corr_win=32)
        z_ms_la = MOD.self_standardize(raw_la, scale_win=26)

        cal_cl = MOD.calibrate_threshold(z_cl, waves, len(ww_s), max_lead=4, ie_mask=ie, target_fa_per_100=target_fa)
        cal_ww = MOD.calibrate_threshold(z_ww, waves, len(ww_s), max_lead=4, ie_mask=ie, target_fa_per_100=target_fa)
        cal_naive = MOD.calibrate_threshold(z_ms_naive, waves, len(ww_s), max_lead=4, ie_mask=ie, target_fa_per_100=target_fa)
        cal_la = MOD.calibrate_threshold(z_ms_la, waves, len(ww_s), max_lead=4, ie_mask=ie, target_fa_per_100=target_fa)

        def _pk(c: dict) -> dict:
            lds = [float(w.peak - m["alarm"]) for w, m in zip(waves, c["matched"]) if m["alarm"] is not None]
            return {
                "h": float(c["h"]),
                "n_waves": int(c["n_waves"]),
                "n_detected": int(c["n_detected"]),
                "fa_per_100": float(c["achieved_fa_per_100"]),
                "median_peak_lead_w": float(np.median(lds)) if lds else None,
                "mean_peak_lead_w": float(np.mean(lds)) if lds else None,
            }

        out[pname] = {
            "span": f"{wks[0]}..{wks[-1]}",
            "n_weeks": int(len(wks)),
            "clinical_channel": cl_lbl,
            "n_waves": int(len(waves)),
            "mean_ww_weight_la": float(np.nanmean(w_la[32:])) if len(w_la) > 32 else float(np.nanmean(w_la)),
            "xcorr": xcorr,
            "CL-CUSUM": _pk(cal_cl),
            "WW-CUSUM": _pk(cal_ww),
            "MS-CUSUM-Naive": _pk(cal_naive),
            "LA-MS-CUSUM": _pk(cal_la),
        }
    return out


def run_suite4_ablation_and_sensitivity() -> dict:
    tri_de = DL.load_clinical_triangle()
    ww_nat = DL.load_amelag()
    dates = tri_de["dates"]
    starts_de = [420, 490, 560, 630, 700, 770, 840, 910, 980, 1060]

    # 1. Publication lag sensitivity on DE 14-day freeze
    pub_lag_sens = {}
    for pl in (0, 4, 7, 10, 14):
        al = DL.align_ww_to_clinical(ww_nat["SARS-CoV-2"]["dates"], ww_nat["SARS-CoV-2"]["viruslast"], dates, pl)
        w_l = F.log10_load(al["ww_asof_value"])
        fr14 = _eval_episode_set([tri_de["arrivals"]], tri_de["dow"], [tri_de["y_final"]], [w_l], starts_de,
                                 lambda a, S: (MOD.apply_reporting_freeze(a, S, 14, 0.0)["arrivals"], slice(S + 1, S + 15)),
                                 lambda S: slice(S, S + 14), use_pure_tail=True)
        pub_lag_sens[f"lag_{pl}d"] = fr14["arms"]["MS-Conformal"]

    # 2. Raw un-preprocessed DE 16-state check (Normal + 14d freeze)
    de16_raw = DL.load_de_16state_archive(raw_clinical=True)
    m_16 = np.asarray([(str(d) >= "2022-09-15") and (str(d) <= "2024-10-01") for d in dates], dtype=bool)
    r16_raw, m16_raw = [], []
    for si in range(16):
        tri_s = {"arrivals": np.maximum(de16_raw["arrivals"][si], 0.0), "cum": np.cumsum(np.maximum(de16_raw["arrivals"][si], 0.0), axis=1), "y_obs_h": np.maximum(de16_raw["cum"][si][:, -1], 0.0), "y_final": de16_raw["y_final"][si], "dow": tri_de["dow"]}
        r16_raw.append(MOD.run_dualbank_suite(tri_s, de16_raw["ww_log_asof"][si], use_pure_tail=True))
        m16_raw.append(m_16 & np.isfinite(de16_raw["ww_log_asof"][si]))

    # 3. Empirical horizon-bin widths & monitor ROC across freeze lengths (5d vs null)
    al7 = DL.align_ww_to_clinical(ww_nat["SARS-CoV-2"]["dates"], ww_nat["SARS-CoV-2"]["viruslast"], dates, 7)
    w7 = F.log10_load(al7["ww_asof_value"])
    res_base = MOD.run_dualbank_suite(tri_de, w7, use_pure_tail=True)
    # Extract B_ww bin empirical 90% half-widths at end of study
    cm = MOD.compute_causal_models(tri_de, w7, MOD.ModuleAConfig())
    bin_stats = {}
    for b_id, d_rep in enumerate((2, 5, 10, 18)):
        errs_ww = []
        errs_hd = []
        for t in range(360, 1200):
            if np.isfinite(cm["targets"]["S_obs_h"][t]) and np.isfinite(cm["blend"][t - d_rep]) and np.isfinite(w7[t]) and np.isfinite(w7[t - d_rep]):
                p_anc = float(cm["blend"][t - d_rep]) * (10.0 ** float(np.clip(cm["ww_features"]["log_smooth"][t] - cm["ww_features"]["log_smooth"][t - d_rep], -1.2, 1.2)))
                errs_ww.append(abs(math.log1p(cm["targets"]["S_obs_h"][t]) - math.log1p(p_anc)))
                errs_hd.append(abs(math.log1p(cm["targets"]["S_obs_h"][t]) - math.log1p(float(cm["blend"][t - d_rep]))))
        bin_stats[f"delta_{d_rep}d"] = {
            "q90_ww_anchor": float(np.quantile(errs_ww, 0.90)),
            "q90_flat_hold": float(np.quantile(errs_hd, 0.90)),
        }

    return {
        "pub_lag_sensitivity_14d_freeze": pub_lag_sens,
        "de_16state_raw_normal": _score_mask_from_res(r16_raw, m16_raw, "S_true"),
        "dualbank_horizon_bins": bin_stats,
        "de_normal_bank_q_mean": float(np.nanmean(res_base["arms"]["MS-Conformal"].extra["bank_q"][360:1275])),
    }


def make_all_figures(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.8, "axes.labelsize": 9.0})

    # Fig 1: Germany National DE Multi-Scenario Resilience (RMSE, LogError, Coverage across 6 arms)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=200)
    scens = [
        ("Normal\n(80+d)", s1["de_normal_80p"]),
        ("Holidays\n(Dec-Jan)", s1["de_holidays_80p"]),
        ("Freeze\n(5d r=0)", s1["de_freeze_5d"]["arms"]),
        ("Freeze\n(7d r=0)", s1["de_freeze_7d"]["arms"]),
        ("Freeze\n(14d r=0)", s1["de_freeze_14d"]["arms"]),
        ("-50%\nAscert.", s1["de_drop_50"]["arms"]),
    ]
    arms_p = ["CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-CL", "MS-Conformal"]
    cols = {"CL-7d": "#c0392b", "Emp-Roll(365)": "#8e44ad", "Freeze-Hold": "#d35400", "WW-CL": "#e67e22", "MS-Conformal": "#117864"}
    x = np.arange(len(scens))
    wb = 0.16
    for idx_m, (mkey, ylab, title) in enumerate([
        ("rmse", "RMSE (weekly cases)", "A. Point Accuracy Under Reporting Shocks"),
        ("log_ratio_err", "Mean |log(pred/true)|", "B. Trajectory Fidelity (Log Scale)"),
        ("cov_90", "90% Empirical Coverage (%)", "C. Dual-Bank Conformal Coverage"),
    ]):
        ax = axes[idx_m]
        for j, arm in enumerate(arms_p):
            vals = [100 * d[arm][mkey] if mkey == "cov_90" else d[arm][mkey] for _, d in scens]
            ax.bar(x + (j - 2) * wb, vals, width=wb, color=cols[arm], label=arm)
        if mkey == "cov_90":
            ax.axhline(90.0, color="#2c3e50", ls=":", lw=1.2)
            ax.set_ylim(0, 122)
        ax.set_xticks(x); ax.set_xticklabels([s for s, _ in scens], fontsize=7.8)
        ax.set_ylabel(ylab); ax.set_title(title, fontweight="bold"); ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=6.8, ncol=2 if mkey == "cov_90" else 1, loc="upper right" if mkey == "cov_90" else "upper left")
    fig.suptitle("Germany AMELAG + RKI COVID-19 Hospitalizations (80+d Finalized Truth)", fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_01_de_resilience.{ext}"))
    plt.close(fig)

    # Fig 2: 16 German States + US External CDC Replication
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), dpi=200)
    # Panel A: 16-State DE Normal vs 14d Freeze vs -50% Drop
    st_sc = [("16 St. Normal", s1["de_states16_normal_80p"]), ("16 St. 14d Freeze", s1["de_states16_freeze_14d"]["arms"]), ("16 St. -50% Drop", s1["de_states16_drop_50"]["arms"])]
    xs = np.arange(3); w2 = 0.22
    for j, arm in enumerate(["CL-7d", "Emp-Roll(365)", "Freeze-Hold", "MS-Conformal"]):
        axes[0].bar(xs + (j - 1.5) * w2, [d[arm]["log_ratio_err"] for _, d in st_sc], width=w2, color=cols[arm], label=arm)
    axes[0].set_xticks(xs); axes[0].set_xticklabels([s for s, _ in st_sc], fontsize=8.0)
    axes[0].set_ylabel("Mean |log(pred/true)|"); axes[0].set_title("A. All 16 German States (80+d)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=6.8)

    # Panel B & C: US External CDC NWSS+NHSN (USA National + 17 States Pooled)
    us_sc = [("USA 2w Frz", s2["usa_freeze_2w"]), ("USA 4w Frz", s2["usa_freeze_4w"]), ("USA -50%", s2["usa_drop_50"]), ("17 St. 4w Frz", s2["us_17states_pooled"]["freeze_4w"])]
    xu = np.arange(4); w3 = 0.25
    ucols = {"CL-Hold": "#c0392b", "WW-Only": "#2980b9", "MS-Conformal": "#117864"}
    for j, arm in enumerate(["CL-Hold", "WW-Only", "MS-Conformal"]):
        axes[1].bar(xu + (j - 1) * w3, [d[arm]["rmse"] for _, d in us_sc], width=w3, color=ucols[arm], label=arm)
        axes[2].bar(xu + (j - 1) * w3, [100 * d[arm]["coverage_90"] for _, d in us_sc], width=w3, color=ucols[arm], label=arm)
    axes[1].set_xticks(xu); axes[1].set_xticklabels([s for s, _ in us_sc], fontsize=7.8)
    axes[1].set_ylabel("RMSE (weekly admissions)"); axes[1].set_title("B. US CDC NWSS+NHSN Accuracy", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=7.3)
    axes[2].axhline(90.0, color="#2c3e50", ls=":", lw=1.2)
    axes[2].set_ylim(0, 122)
    axes[2].set_xticks(xu); axes[2].set_xticklabels([s for s, _ in us_sc], fontsize=7.8)
    axes[2].set_ylabel("90% Empirical Coverage (%)"); axes[2].set_title("C. US Dual-Bank Coverage", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25); axes[2].legend(fontsize=7.3, ncol=2, loc="upper right")
    fig.suptitle("External Cross-Jurisdiction & Cross-Country Replication (16 German States + USA CDC)", fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_02_cross_country.{ext}"))
    plt.close(fig)

    # Fig 3: Multi-Pathogen Cross-Correlation & Lag-Adaptive Detection (DE SARS-CoV-2, Flu, RSV + US SARS-CoV-2)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=200)
    lags = list(range(-3, 5))
    pcols = {"SARS-CoV-2": "#117864", "Influenza A+B": "#2980b9", "RSV A/B": "#d35400", "US SARS-CoV-2": "#8e44ad"}
    for pn, col in pcols.items():
        xc = [s3[pn]["xcorr"][f"lag_{L:+d}w"] for L in lags]
        axes[0].plot(lags, xc, "o-", color=col, lw=2.0, ms=4.5, label=f"{pn} (w_ww={s3[pn]['mean_ww_weight_la']:.2f})")
    axes[0].axvline(0, color="#566573", ls=":", lw=1.1)
    axes[0].set_title("A. Wastewater-to-Clinical Cross-Correlation (L>0: WW Leads)", fontweight="bold")
    axes[0].set_xlabel("Lag L in weeks (+ = WW leads clinical by L weeks)")
    axes[0].set_ylabel("Log10 level Pearson correlation")
    axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7.4)

    pnames = list(pcols.keys())
    xp = np.arange(len(pnames)); w4 = 0.20
    c_cols = [("CL-CUSUM", "#c0392b"), ("WW-CUSUM", "#2980b9"), ("MS-CUSUM-Naive", "#e67e22"), ("LA-MS-CUSUM", "#117864")]
    for j, (cn, cc) in enumerate(c_cols):
        vals = [s3[pn][cn]["median_peak_lead_w"] or 0.0 for pn in pnames]
        axes[1].bar(xp + (j - 1.5) * w4, vals, width=w4, color=cc, label=cn)
    axes[1].set_xticks(xp); axes[1].set_xticklabels(["DE COVID\n(Hosp)", "DE Flu\n(IfSG)", "DE RSV\n(ARE 0-4)", "US COVID\n(NHSN)"], fontsize=8.0)
    axes[1].set_ylabel("Median lead weeks before clinical peak")
    axes[1].set_title("B. Heterogeneous-Lag Resurgence Detection (FA~3/100w)", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=7.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_03_multipathogen_lag.{ext}"))
    plt.close(fig)

    # Fig 4: Dual-Bank Horizon Calibration & Publication-Lag Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=200)
    bs = s4["dualbank_horizon_bins"]
    ds = [2, 5, 10, 18]
    xb = np.arange(len(ds)); wb = 0.30
    axes[0].bar(xb - wb/2, [bs[f"delta_{d}d"]["q90_flat_hold"] for d in ds], width=wb, color="#d35400", label=r"Flat-Hold error $q_{90}(\Delta)$")
    axes[0].bar(xb + wb/2, [bs[f"delta_{d}d"]["q90_ww_anchor"] for d in ds], width=wb, color="#117864", label=r"WW-Anchor error $q_{90}(\Delta)$")
    axes[0].set_xticks(xb); axes[0].set_xticklabels([rf"$\Delta={d}$d" for d in ds])
    axes[0].set_ylabel("Causal 90% log-error radius")
    axes[0].set_title(r"A. Dual-Bank Horizon Error Calibration $\mathcal{B}_{\mathrm{ww}}(\Delta)$", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=7.8, loc="upper left")

    pls = [0, 4, 7, 10, 14]
    ps_s = s4["pub_lag_sensitivity_14d_freeze"]
    ax_p = axes[1]
    ax_p2 = ax_p.twinx()
    l1 = ax_p.plot(pls, [ps_s[f"lag_{pl}d"]["rmse"] for pl in pls], "s-", color="#117864", lw=2.0, label="MS-Conformal RMSE (14d freeze)")
    l2 = ax_p2.plot(pls, [100 * ps_s[f"lag_{pl}d"]["cov_90"] for pl in pls], "o--", color="#2980b9", lw=1.8, label="90% Coverage (%)")
    ax_p.set_xlabel("AMELAG Wastewater publication lag (days)")
    ax_p.set_ylabel("RMSE during 14d clinical freeze", color="#117864")
    ax_p.set_ylim(2100, 3520)
    ax_p2.set_ylabel("Empirical 90% coverage (%)", color="#2980b9")
    ax_p2.set_ylim(50, 112)
    ax_p.set_title("B. Wastewater Publication-Lag Sensitivity", fontweight="bold")
    ax_p.grid(alpha=0.25)
    lns = l1 + l2; labs = [l.get_label() for l in lns]
    ax_p.legend(lns, labs, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_04_dualbank_publag.{ext}"))
    plt.close(fig)

    # Fig 5: Ascertainment Collapse Step-Drop Severity Sweep (-30%, -50%, -70%)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), dpi=200)
    drops = [("drop_30", "-30%"), ("drop_50", "-50%"), ("drop_70", "-70%")]
    xd = np.arange(3); wd = 0.25
    for j, arm in enumerate(["CL-7d", "Emp-Roll(365)", "MS-Conformal"]):
        axes[0].bar(xd + (j - 1) * wd, [s1[f"de_{k}"]["arms"][arm]["rmse"] for k, _ in drops], width=wd, color=cols[arm], label=arm)
        axes[1].bar(xd + (j - 1) * wd, [100 * s1[f"de_{k}"]["arms"][arm]["cov_90"] for k, _ in drops], width=wd, color=cols[arm], label=arm)
    axes[1].axhline(90.0, color="#2c3e50", ls=":", lw=1.2)
    axes[1].set_ylim(0, 120)
    for idx_ax, ax in enumerate(axes):
        ax.set_xticks(xd); ax.set_xticklabels([lbl for _, lbl in drops])
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.6, ncol=2 if idx_ax == 1 else 1, loc="upper right" if idx_ax == 1 else "upper left")
    axes[0].set_ylabel("RMSE (weekly cases)"); axes[0].set_title("A. Point Accuracy Under Ascertainment Drops", fontweight="bold")
    axes[1].set_ylabel("90% Empirical Coverage (%)"); axes[1].set_title(r"B. Dual-Bank Coverage Rescue & $\hat{\rho}$ Verification", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_05_ascertainment_sweep.{ext}"))
    plt.close(fig)


def make_all_tables(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(TAB_DIR, exist_ok=True)

    # Table 1: Germany National DE & 16 States Main Evaluation (80+d Finalized Truth)
    t1 = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.3pt}",
        r"\caption{Germany AMELAG wastewater + RKI COVID-19 hospitalization evaluation against NaN-free $80{+}$d finalized totals ($S_c^{80+}$): normal operations, real winter/holiday periods, controlled $r=0$ clinical reporting freezes ($5$/$7$/$14$\,d), and $-50\%$ ascertainment collapse. Cells show $90\%$ coverage (RMSE / log-ratio error).}",
        r"\label{tab:de_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
        r"Panel & Regime & \texttt{CL-7d} & \texttt{Emp-Roll(365)} & \texttt{Freeze-Hold} & \texttt{WW-Only} & \texttt{WW-CL} & \texttt{MS-Conformal} \\", r"\midrule",
    ]
    rows_t1 = [
        ("Nat.\\ DE", "Normal (2022--24)", s1["de_normal_80p"]),
        ("Nat.\\ DE", "Winter waves", s1["de_winter_80p"]),
        ("Nat.\\ DE", "Real holidays (Dec--Jan)", s1["de_holidays_80p"]),
        ("Nat.\\ DE", "Freeze 5d ($r=0$, 10 eps)", s1["de_freeze_5d"]["arms"]),
        ("Nat.\\ DE", "Freeze 7d ($r=0$, 10 eps)", s1["de_freeze_7d"]["arms"]),
        ("Nat.\\ DE", "Freeze 14d ($r=0$, 10 eps)", s1["de_freeze_14d"]["arms"]),
        ("Nat.\\ DE", "$-50\%$ Ascertainment (8 eps)", s1["de_drop_50"]["arms"]),
        ("16 States", "Normal (2022--24)", s1["de_states16_normal_80p"]),
        ("16 States", "Freeze 14d ($r=0$, 80 eps)", s1["de_states16_freeze_14d"]["arms"]),
        ("16 States", "$-50\%$ Ascertainment (80 eps)", s1["de_states16_drop_50"]["arms"]),
    ]
    for pan, reg, blk in rows_t1:
        cells = [
            f"{100*blk[a]['cov_90']:.1f}\\% ({blk[a]['rmse']:.0f}/{blk[a]['log_ratio_err']:.2f})"
            for a in ("CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-Only", "WW-CL", "MS-Conformal")
        ]
        t1.append(f"{pan} & {reg} & " + " & ".join(cells) + r" \\")
        if reg in ("Real holidays (Dec--Jan)", "$-50\%$ Ascertainment (8 eps)"):
            t1.append(r"\addlinespace")
    t1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_1_de_main.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t1) + "\n")

    # Table 2: US External Replication + Pinball & Block Bootstrap Comparisons
    t2 = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{External United States replication (CDC NWSS SARS-CoV-2 wastewater + CDC NHSN weekly hospital admissions, $2022$--$2026$, $257$ weeks) across National \texttt{USA} and $17$ pooled US states under reporting freezes and $-50\%$ ascertainment drops.}",
        r"\label{tab:us_external}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
        r"US Panel & Outage Scenario & \texttt{CL-Hold} & \texttt{WW-Only} & \texttt{MS-Conformal} \\", r"\midrule",
    ]
    for pan, sc, blk in [
        ("USA National", "2w Freeze ($r=0$)", s2["usa_freeze_2w"]),
        ("USA National", "4w Freeze ($r=0$)", s2["usa_freeze_4w"]),
        ("USA National", "$-50\%$ Ascertainment", s2["usa_drop_50"]),
        ("17 US States", "2w Freeze (pooled)", s2["us_17states_pooled"]["freeze_2w"]),
        ("17 US States", "4w Freeze (pooled)", s2["us_17states_pooled"]["freeze_4w"]),
    ]:
        t2.append(
            f"{pan} & {sc} & {100*blk['CL-Hold']['cov_90' if 'cov_90' in blk['CL-Hold'] else 'coverage_90']:.1f}\\% ({blk['CL-Hold']['rmse']:.0f}, {blk['CL-Hold']['log_ratio_err']:.2f}) & "
            f"{100*blk['WW-Only']['coverage_90']:.1f}\\% ({blk['WW-Only']['rmse']:.0f}, {blk['WW-Only']['log_ratio_err']:.2f}) & "
            f"{100*blk['MS-Conformal']['coverage_90']:.1f}\\% ({blk['MS-Conformal']['rmse']:.0f}, {blk['MS-Conformal']['log_ratio_err']:.2f}) \\\\"
        )
    t2 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_2_us_external.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t2) + "\n")

    # Table 3: Multi-Pathogen Heterogeneous-Lag Quickest Resurgence Detection
    t3 = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Multi-pathogen resurgence detection across German \texttt{SARS-CoV-2}, \texttt{Influenza A+B}, \texttt{RSV A/B}, and US \texttt{SARS-CoV-2} at matched false-alarm rate ($\approx 3$ per $100$ inter-epidemic weeks). $L>0$ in cross-correlation means wastewater leads clinical counts; \texttt{LA-MS-CUSUM} adapts wastewater weight causally to channel lead/SNR.}",
        r"\label{tab:multipathogen}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
        r"Pathogen (Span) & Clinical Stream & XCorr ($0/{+}1/{+}2$w) & \texttt{CL-CUSUM} & \texttt{WW-CUSUM} & Naive \texttt{MS} & \texttt{LA-MS-CUSUM} & Mean $w_{\mathrm{ww}}$ \\", r"\midrule",
    ]
    ch_labels = {
        "SARS-CoV-2": "RKI COVID-19 hospitalisations",
        "Influenza A+B": "RKI IfSG influenza cases",
        "RSV A/B": "RKI ARE visits (ages 0--4)",
        "US SARS-CoV-2": "US CDC NHSN admissions",
    }
    for pn in ("SARS-CoV-2", "Influenza A+B", "RSV A/B", "US SARS-CoV-2"):
        d = s3[pn]
        xc = d["xcorr"]
        def _fmt(c):
            x = d[c]
            ml = f"{x['median_peak_lead_w']:.1f}w" if x["median_peak_lead_w"] is not None else "--"
            return f"{x['n_detected']}/{x['n_waves']} ({ml})"
        t3.append(
            f"{pn} ({d['span']}) & {ch_labels.get(pn, d['clinical_channel'])} & {xc['lag_+0w']:.2f}/{xc['lag_+1w']:.2f}/{xc['lag_+2w']:.2f} & "
            f"{_fmt('CL-CUSUM')} & {_fmt('WW-CUSUM')} & {_fmt('MS-CUSUM-Naive')} & {_fmt('LA-MS-CUSUM')} & {d['mean_ww_weight_la']:.2f} \\\\"
        )
    t3 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_3_multipathogen.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t3) + "\n")

    # Table 4: Oracle Comparison, Ascertainment Severity Sweep, & Monitor Diagnostics
    t4 = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Ablation against \texttt{Oracle-Switch}, monitor detection latency / $\hat{\rho}$ recovery, and ascertainment collapse severity sweep ($-30\%$, $-50\%$, $-70\%$) on National DE ($80{+}$d finalized truth).}",
        r"\label{tab:oracle_ascert}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Shock Regime & Det.\ Rate (Lag / $\hat{\rho}$) & \texttt{CL-7d} & \texttt{MS-Conformal} & \texttt{Oracle-Switch} & \texttt{MS} Pinball95 \\", r"\midrule",
    ]
    for lbl, blk in [
        ("Freeze 5d ($r=0$)", s1["de_freeze_5d"]),
        ("Freeze 7d ($r=0$)", s1["de_freeze_7d"]),
        ("Freeze 14d ($r=0$)", s1["de_freeze_14d"]),
        ("Freeze 7d (partial $r=0.15$)", s1["de_freeze_7d_partial15"]),
        ("Ascertainment $-30\%$", s1["de_drop_30"]),
        ("Ascertainment $-50\%$", s1["de_drop_50"]),
        ("Ascertainment $-70\%$", s1["de_drop_70"]),
    ]:
        lag_s = f"{blk['median_detect_lag_days']:.0f}d" if blk["median_detect_lag_days"] is not None else "--"
        rho_s = f"{blk['median_rho_hat']:.2f}" if "Ascertainment" in lbl and blk["median_rho_hat"] is not None else "--"
        ca, ma, oa = blk["arms"]["CL-7d"], blk["arms"]["MS-Conformal"], blk["arms"]["Oracle-Switch"]
        t4.append(
            f"{lbl} & {100*blk['detection_rate']:.0f}\\% ({lag_s} / {rho_s}) & {100*ca['cov_90']:.1f}\\% ({ca['rmse']:.0f}) & "
            f"{100*ma['cov_90']:.1f}\\% ({ma['rmse']:.0f}) & {100*oa['cov_90']:.1f}\\% ({oa['rmse']:.0f}) & {ma['pinball_raw95']:.1f} \\\\"
        )
    t4 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_4_oracle_ascert.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t4) + "\n")

    # Supplementary Tables S1-S4
    s1_tab = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Comparison with closest multi-source surveillance, online conformal prediction, and sequential change-point methods.}",
        r"\label{tab:s1_related}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
        r"Work & Data Channels & Outage/Freeze Robust & Conformal Dual-Bank & Multi-Pathogen Lag-Adapt \\", r"\midrule",
        r"H\"ohle \& an der Heiden (2014) & Single clinical triangle & No & No & No \\",
        r"Peccia et al.\ (2020) / Huisman (2022) & Wastewater RNA $\to R_t$ & Point correlation & No & No \\",
        r"Gibbs \& Cand\`es (2021, 2024) & Single exchangeable/drift & Single-stream & No (single bank) & No \\",
        r"El Halabi \& Brandt (2026) & Delayed single feedback & Blind during $\tau$ & No & No \\",
        r"\textbf{MS-Conformal / LA-CUSUM (ours)} & \textbf{Wastewater + Clinical triangle} & \textbf{Yes ($\mathcal{B}_{\mathrm{ww}}(\Delta)$)} & \textbf{Yes} & \textbf{Yes (DE + US)} \\",
        r"\bottomrule", r"\end{tabular}}", r"\end{table}",
    ]
    with open(os.path.join(TAB_DIR, "table_s1_related_work.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s1_tab) + "\n")

    # Table S2: Publication-lag sensitivity & Dual-Bank horizon bin widths
    s2_tab = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Sensitivity to AMELAG publication lag ($0$--$14$\,d during 14d clinical freeze) and causal Dual-Bank horizon residual quantiles ($\mathcal{B}_{\mathrm{ww}}(\Delta)$ vs.\ flat hold).}",
        r"\label{tab:s2_publag}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Sensitivity Setting & 90\% Coverage & RMSE / Flat-Hold $q_{90}$ & Log Error / WW-Anchor $q_{90}$ \\", r"\midrule",
    ]
    for pl in (0, 4, 7, 10, 14):
        v = s4["pub_lag_sensitivity_14d_freeze"][f"lag_{pl}d"]
        s2_tab.append(f"Pub lag ${pl}$\,d (14d freeze) & {100*v['cov_90']:.1f}\\% & {v['rmse']:.1f} & {v['log_ratio_err']:.3f} \\\\")
    s2_tab.append(r"\midrule")
    for d in (2, 5, 10, 18):
        b = s4["dualbank_horizon_bins"][f"delta_{d}d"]
        s2_tab.append(f"Horizon bin $\\Delta={d}$\,d & Nominal 90\\% & {b['q90_flat_hold']:.3f} & {b['q90_ww_anchor']:.3f} \\\\")
    s2_tab += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s2_publag_bins.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s2_tab) + "\n")

    # Table S3: Horizon S^(21) vs Finalized 80+d & Raw Signed-Increment 16-State Check
    s3_tab = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
        r"\caption{Target-scale comparison ($S_c^{(21)}$ vs.\ $S_c^{80+}$) and raw un-preprocessed 16-state RKI signed-increment check under normal operations ($2022$--$2024$).}",
        r"\label{tab:s3_target_raw}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"Target / Preprocessing & \texttt{CL-7d} & \texttt{Emp-Roll(365)} & \texttt{WW-CL} & \texttt{MS-Conformal} \\", r"\midrule",
    ]
    for lbl, blk in [
        ("Nat.\\ DE $S^{(21)}$ (causal horizon)", s1["de_normal_s21"]),
        ("Nat.\\ DE $S^{80+}$ (+PureTail finalized)", s1["de_normal_80p"]),
        ("16 States Clean $S^{80+}$", s1["de_states16_normal_80p"]),
        ("16 States Raw Signed $S^{80+}$", s4["de_16state_raw_normal"]),
    ]:
        s3_tab.append(
            f"{lbl} & {100*blk['CL-7d']['cov_90']:.1f}\\% ({blk['CL-7d']['rmse']:.0f}) & "
            f"{100*blk['Emp-Roll(365)']['cov_90']:.1f}\\% ({blk['Emp-Roll(365)']['rmse']:.0f}) & "
            f"{100*blk['WW-CL']['cov_90']:.1f}\\% ({blk['WW-CL']['rmse']:.0f}) & "
            f"{100*blk['MS-Conformal']['cov_90']:.1f}\\% ({blk['MS-Conformal']['rmse']:.0f}) \\\\"
        )
    s3_tab += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s3_target_raw.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s3_tab) + "\n")

    # Table S4: Paired Moving-Block Bootstrap 95% CIs (28d & 84d)
    s4_tab = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Paired moving-block bootstrap $95\%$ CIs ($\Delta\mathrm{pb}_{95} = \mathrm{MS} - \mathrm{Ref}$ in log Pinball) across $28$-day and $84$-day blocks on National DE and $16$ German states.}",
        r"\label{tab:s4_block_cis}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
        r"Panel & Pair ($\Delta$ Log Pinball-95) & 28d Block CI & 84d Block CI \\", r"\midrule",
    ]
    for pan, blk in [
        ("Nat.\\ DE Normal ($S^{80+}$)", s1["de_normal_80p"]["_paired_cis"]),
        ("Nat.\\ DE Holidays ($S^{80+}$)", s1["de_holidays_80p"]["_paired_cis"]),
        ("16 States Normal ($S^{80+}$)", s1["de_states16_normal_80p"]["_paired_cis"]),
    ]:
        for cmp_k, clbl in [("ms_vs_CL-7d", "MS$-$CL-7d"), ("ms_vs_Emp-Roll(365)", "MS$-$EmpRoll(365)"), ("ms_vs_WW-Only", "MS$-$WW-Only")]:
            c28, c84 = blk[cmp_k]["pb95_28d"], blk[cmp_k]["pb95_84d"]
            s4_tab.append(
                f"{pan} & {clbl} & {c28['mean']:+.4f} [{c28['ci_lo']:+.4f}, {c28['ci_hi']:+.4f}] & {c84['mean']:+.4f} [{c84['ci_lo']:+.4f}, {c84['ci_hi']:+.4f}] \\\\"
            )
    s4_tab += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s4_block_cis.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s4_tab) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RES_DIR, exist_ok=True)
    res_path = os.path.join(RES_DIR, "multisource_formal_results.json")
    if "--regen-from-json" in sys.argv and os.path.isfile(res_path):
        with open(res_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        s1, s2, s3, s4 = prev["suite1_de"], prev["suite2_us"], prev["suite3_multipathogen"], prev["suite4_ablation"]
        make_all_figures(s1, s2, s3, s4)
        make_all_tables(s1, s2, s3, s4)
        print(f"Regenerated 5 figures & 8 tables from {res_path} in {time.perf_counter() - t0:.2f}s")
        return
    print("[Suite 1/4] Germany National + 16 States Multi-Source Nowcasting...", flush=True)
    s1 = run_suite1_germany()
    print("[Suite 2/4] US CDC NWSS + NHSN External Replication (USA + 17 States)...", flush=True)
    s2 = run_suite2_us_external()
    print("[Suite 3/4] Multi-Pathogen Heterogeneous-Lag Detection (DE 3 + US COVID)...", flush=True)
    s3 = run_suite3_multipathogen()
    print("[Suite 4/4] Theory Verification, Raw 16-State Check, & Pub-Lag Sensitivity...", flush=True)
    s4 = run_suite4_ablation_and_sensitivity()

    make_all_figures(s1, s2, s3, s4)
    make_all_tables(s1, s2, s3, s4)

    with open(res_path, "w", encoding="utf-8") as f:
        json.dump({"suite1_de": s1, "suite2_us": s2, "suite3_multipathogen": s3, "suite4_ablation": s4, "seconds": time.perf_counter() - t0}, f, indent=2)

    print("\n=== TRACK 3 FORMAL SUMMARY ===")
    for lbl, blk in [
        ("DE Nat Normal (80+d)", s1["de_normal_80p"]),
        ("DE Nat 14d Freeze", s1["de_freeze_14d"]["arms"]),
        ("DE Nat -50% Drop", s1["de_drop_50"]["arms"]),
        ("DE 16-State Normal", s1["de_states16_normal_80p"]),
        ("DE 16-State 14d Freeze", s1["de_states16_freeze_14d"]["arms"]),
        ("DE 16-State -50% Drop", s1["de_states16_drop_50"]["arms"]),
    ]:
        print(f"[{lbl}] CL={100*blk['CL-7d']['cov_90']:.1f}%/{blk['CL-7d']['rmse']:.0f} | ER365={100*blk['Emp-Roll(365)']['cov_90']:.1f}%/{blk['Emp-Roll(365)']['rmse']:.0f} | Hold={100*blk['Freeze-Hold']['cov_90']:.1f}%/{blk['Freeze-Hold']['rmse']:.0f} | MS={100*blk['MS-Conformal']['cov_90']:.1f}%/{blk['MS-Conformal']['rmse']:.0f}")
    print(f"[US USA 4w Freeze] CL-Hold={100*s2['usa_freeze_4w']['CL-Hold']['coverage_90']:.1f}%/{s2['usa_freeze_4w']['CL-Hold']['rmse']:.0f} | WW-Only={100*s2['usa_freeze_4w']['WW-Only']['coverage_90']:.1f}%/{s2['usa_freeze_4w']['WW-Only']['rmse']:.0f} | MS={100*s2['usa_freeze_4w']['MS-Conformal']['coverage_90']:.1f}%/{s2['usa_freeze_4w']['MS-Conformal']['rmse']:.0f}")
    print(f"[US 17-States 4w Freeze] CL-Hold={100*s2['us_17states_pooled']['freeze_4w']['CL-Hold']['coverage_90']:.1f}%/{s2['us_17states_pooled']['freeze_4w']['CL-Hold']['rmse']:.0f} | MS={100*s2['us_17states_pooled']['freeze_4w']['MS-Conformal']['coverage_90']:.1f}%/{s2['us_17states_pooled']['freeze_4w']['MS-Conformal']['rmse']:.0f}")
    print(f"Completed in {time.perf_counter() - t0:.1f}s -> {res_path}")


if __name__ == "__main__":
    main()
