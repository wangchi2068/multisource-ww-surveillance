#!/usr/bin/env python3
"""
Formal 4-suite experiment & artifact generator for `multisource-ww-surveillance`:
  Suite 1: Germany National DE & All 16 Bundesländer COVID-19 Hospitalizations + AMELAG Wastewater
           (Normal 2022-24, Winter waves, Real Holidays, r=0 5/7/14d & r=0.15 7d freezes,
            -30%/-50%/-70% ascertainment drops; scored on both S^(21) and NaN-free 80+d finalized truth;
            all 7 arms with circular 28d/84d block bootstrap & episode-clustered CIs).
  Suite 2: External United States Replication (CDC NWSS + CDC NHSN, USA National + 17 States, 257 weeks,
           strict 1-week NWSS publication lag & causal weekly clinical monitor + Oracle-Switch).
  Suite 3: Multi-Pathogen Cross-Correlation & Causal 4-Week Freeze Bridging
           (DE SARS-CoV-2, DE Influenza A+B, DE RSV A/B, US SARS-CoV-2) with shrinkage elasticity beta_hat.
  Suite 4: Sensitivity & Theoretical Diagnostics (`pub_lag` sweep, 5-bin B_ww(Delta) deployed formula check,
           and unclipped raw signed-increment 16-state RKI check retaining all negative revisions).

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
    """Aggregate exact metrics & gap-aware circular block CIs across N=1 (DE) or N=16 (States)."""
    out = {}
    for arm in ARMS_ORDER:
        y_all, p_all, l_all, h_all = [], [], [], []
        pb_t_rows, lre_t_rows = [], []
        for r, mk in zip(res_list, mask_list):
            yt = r["targets"][target_key]
            ao = r["arms"][arm]
            ok = mk & np.isfinite(yt) & np.isfinite(ao.point) & np.isfinite(ao.hi) & np.isfinite(ao.lo)
            y_all.append(yt[ok]); p_all.append(ao.point[ok]); l_all.append(ao.lo[ok]); h_all.append(ao.hi[ok])
            pb_v = np.full(yt.shape, np.nan)
            le_v = np.full(yt.shape, np.nan)
            pb_v[ok] = _pinball_arr(np.log1p(np.maximum(yt[ok], 0.0)), np.log1p(np.maximum(ao.hi[ok], 0.0)), 0.95)
            le_v[ok] = np.abs(np.log1p(np.maximum(ao.point[ok], 0.0)) - np.log1p(np.maximum(yt[ok], 0.0)))
            pb_t_rows.append(pb_v); lre_t_rows.append(le_v)
        yc = np.concatenate(y_all); pc = np.concatenate(p_all); lc = np.concatenate(l_all); hc = np.concatenate(h_all)
        ly, lp, lh, ll = np.log1p(np.maximum(yc, 0.0)), np.log1p(np.maximum(pc, 0.0)), np.log1p(np.maximum(hc, 0.0)), np.log1p(np.maximum(lc, 0.0))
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


def _normal_monitor_diagnostics(res_list: List[dict], mask_list: List[np.ndarray]) -> dict:
    tot_d = st1_d = st2_d = 0
    slack_sum = 0.0
    n_sc = 0
    for r, mk in zip(res_list, mask_list):
        st = r["health"].state[mk]
        tot_d += int(st.size)
        st1_d += int(np.sum(st == 1))
        st2_d += int(np.sum(st == 2))
        slk = r["arms"]["MS-Conformal"].extra["clip_slack"][mk]
        slack_sum += float(np.sum(slk))
        n_sc += int(slk.size)
    return {
        "n_days": int(tot_d),
        "false_switch_rate": float((st1_d + st2_d) / max(tot_d, 1)),
        "false_st1_rate": float(st1_d / max(tot_d, 1)),
        "false_st2_rate": float(st2_d / max(tot_d, 1)),
        "mean_clip_slack": float(slack_sum / max(n_sc, 1)),
    }


def _eval_episode_set(
    arr_list: List[np.ndarray],
    dow: np.ndarray,
    yfin_list: List[np.ndarray],
    ww_list: List[np.ndarray],
    starts: List[int],
    shock_fn,
    win_fn,
    shock_kind: str = "freeze",
    freeze_len: int = 14,
    use_pure_tail: bool = True,
    mon_cfg: MOD.MonitorConfig | None = None,
) -> dict:
    """Run multi-start freeze or ascertainment episodes with clean transition accounting & clustered CIs."""
    agg = {arm: {"y": [], "p": [], "lo": [], "hi": [], "pb_row": [], "lre_row": [], "cid": []} for arm in ARMS_ORDER}
    det_lags: List[int] = []
    rho_ests: List[float] = []
    n_pre_alarmed = 0
    n_st1_eps = 0
    n_st2_eps = 0
    oracle_state_code = 1 if shock_kind == "freeze" else 2

    for S in starts:
        ora_mask = np.zeros(dow.size, dtype=np.int64)
        ora_mask[win_fn(S)] = oracle_state_code
        for arr, yfin, wlog in zip(arr_list, yfin_list, ww_list):
            arr_s, eval_sl = shock_fn(arr, S)
            cum_s = np.cumsum(arr_s, axis=1)
            tri_s = {"arrivals": arr_s, "cum": cum_s, "y_obs_h": cum_s[:, -1].copy(), "y_final": yfin, "dow": dow}
            r = MOD.run_dualbank_suite(tri_s, wlog, use_pure_tail=use_pure_tail, oracle_mask=ora_mask, mon_cfg=mon_cfg)

            if r["health"].state[S - 1] != 0:
                n_pre_alarmed += 1

            if shock_kind == "freeze":
                mon_win = r["health"].state[S : S + freeze_len]
                # Require new state=1 transition inside freeze window (or active state=1 if already fresh)
                hits_st1 = np.where(mon_win == 1)[0]
                if r["health"].state[S - 1] == 0 and hits_st1.size > 0:
                    det_lags.append(int(hits_st1[0]))
                    n_st1_eps += 1
                elif np.any(mon_win == 2):
                    n_st2_eps += 1
            else:
                mon_win = r["health"].state[S : S + 42]
                hits_any = np.where(mon_win != 0)[0]
                if np.any(mon_win == 1):
                    n_st1_eps += 1
                if np.any(mon_win == 2):
                    n_st2_eps += 1
                if r["health"].state[S - 1] == 0 and hits_any.size > 0:
                    det_lags.append(int(hits_any[0]))

            rho_v = r["health"].asc_rho[S + 14 : S + 42] if shock_kind == "ascert" else r["health"].asc_rho[eval_sl]
            rho_f = rho_v[np.isfinite(rho_v)]
            if rho_f.size > 0:
                rho_ests.append(float(np.median(rho_f)))

            yt = r["targets"]["S_true"][eval_sl] if use_pure_tail else r["targets"]["S_obs_h"][eval_sl]
            for arm in ARMS_ORDER:
                ao = r["arms"][arm]
                p, lo, hi = ao.point[eval_sl], ao.lo[eval_sl], ao.hi[eval_sl]
                ok = np.isfinite(yt) & np.isfinite(p) & np.isfinite(lo) & np.isfinite(hi)
                if ok.any():
                    yv, pv, lov, hiv = yt[ok], p[ok], lo[ok], hi[ok]
                    agg[arm]["y"].append(yv); agg[arm]["p"].append(pv); agg[arm]["lo"].append(lov); agg[arm]["hi"].append(hiv)
                    agg[arm]["pb_row"].append(_pinball_arr(np.log1p(yv), np.log1p(hiv), 0.95))
                    agg[arm]["lre_row"].append(np.abs(np.log1p(pv) - np.log1p(yv)))
                    agg[arm]["cid"].append(np.full(yv.shape, int(S), dtype=np.int64))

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
            "_pb_vec": np.concatenate(agg[arm]["pb_row"]),
            "_le_vec": np.concatenate(agg[arm]["lre_row"]),
            "_cid": np.concatenate(agg[arm]["cid"]),
        }

    paired_cis = {}
    ms_pb, ms_le, cids = arms_out["MS-Conformal"]["_pb_vec"], arms_out["MS-Conformal"]["_le_vec"], arms_out["MS-Conformal"]["_cid"]
    for cmp_arm in ("CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-Only"):
        paired_cis[f"ms_vs_{cmp_arm}"] = {
            "pb95_clustered": SB.episode_clustered_bootstrap_diff(ms_pb, arms_out[cmp_arm]["_pb_vec"], cids),
            "lre_clustered": SB.episode_clustered_bootstrap_diff(ms_le, arms_out[cmp_arm]["_le_vec"], cids),
        }
    for arm in ARMS_ORDER:
        del arms_out[arm]["_pb_vec"]
        del arms_out[arm]["_le_vec"]
        del arms_out[arm]["_cid"]

    n_tot_eps = max(len(starts) * len(arr_list), 1)
    return {
        "n_episodes": int(len(starts) * len(arr_list)),
        "n_clusters": int(len(starts)),
        "n_pre_alarmed": int(n_pre_alarmed),
        "n_state1_episodes": int(n_st1_eps),
        "n_state2_episodes": int(n_st2_eps),
        "detection_rate": float(len(det_lags) / n_tot_eps),
        "median_detect_lag_days": float(np.median(det_lags)) if det_lags else -1.0,
        "median_rho_hat": float(np.median(rho_ests)) if rho_ests else 1.0,
        "arms": arms_out,
        "clustered_cis": paired_cis,
    }


def run_suite1_germany() -> dict:
    tri_de = DL.load_clinical_triangle()
    ww_nat = DL.load_amelag()
    al_nat = DL.align_ww_to_clinical(ww_nat["SARS-CoV-2"]["dates"], ww_nat["SARS-CoV-2"]["viruslast"], tri_de["dates"], 7)
    w_nat = F.log10_load(al_nat["ww_asof_value"])

    de16 = DL.load_de_16state_archive(raw_clinical=False)
    dates = tri_de["dates"]
    dow = tri_de["dow"]

    m_base = np.asarray([(str(d) >= "2022-04-15") and (str(d) <= "2024-10-01") for d in dates], dtype=bool)
    m_win = m_base & np.asarray([((str(d)[5:] >= "10-15") or (str(d)[5:] <= "03-15")) for d in dates], dtype=bool)
    m_hol = m_base & np.asarray([((str(d)[5:] >= "12-20") or (str(d)[5:] <= "01-10")) for d in dates], dtype=bool)

    r_de_80p = MOD.run_dualbank_suite(tri_de, w_nat, use_pure_tail=True)
    r_de_s21 = MOD.run_dualbank_suite(tri_de, w_nat, use_pure_tail=False)

    # Consistent MonitorConfig (dead_gate=8.0) across ALL 16-state runs
    st_mon = MOD.MonitorConfig(dead_gate=8.0)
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
        r_s = MOD.run_dualbank_suite(tri_s, de16["ww_log_asof"][si], use_pure_tail=True, mon_cfg=st_mon)
        r16_list.append(r_s)
        m_ok = m_16_base & np.isfinite(de16["ww_log_asof"][si])
        m16_all_l.append(m_ok)
        m16_win_l.append(m_ok & m_16_win)

    # 10 start dates spanning 2022-05-31 .. 2024-03-01
    starts_de = [420, 490, 560, 630, 700, 770, 840, 910, 980, 1060]
    de_fr5 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_de,
                               lambda a, S: (MOD.apply_reporting_freeze(a, S, 5, 0.0)["arrivals"], slice(S + 1, S + 6)),
                               lambda S: slice(S, S + 5), shock_kind="freeze", freeze_len=5, use_pure_tail=True)
    de_fr7 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_de,
                               lambda a, S: (MOD.apply_reporting_freeze(a, S, 7, 0.0)["arrivals"], slice(S + 1, S + 8)),
                               lambda S: slice(S, S + 7), shock_kind="freeze", freeze_len=7, use_pure_tail=True)
    de_fr14 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_de,
                                lambda a, S: (MOD.apply_reporting_freeze(a, S, 14, 0.0)["arrivals"], slice(S + 1, S + 15)),
                                lambda S: slice(S, S + 14), shock_kind="freeze", freeze_len=14, use_pure_tail=True)
    de_fr7_part = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_de,
                                    lambda a, S: (MOD.apply_reporting_freeze(a, S, 7, 0.15)["arrivals"], slice(S + 1, S + 8)),
                                    lambda S: slice(S, S + 7), shock_kind="freeze", freeze_len=7, use_pure_tail=True)

    # 8 start dates spanning 2022-08-19 .. 2024-02-20
    starts_asc = [500, 580, 660, 740, 820, 900, 980, 1050]
    de_drop30 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_asc,
                                  lambda a, S: (MOD.apply_ascertainment_drop(a, S, 0.70)["arrivals"], slice(S + 14, S + 42)),
                                  lambda S: slice(S, S + 42), shock_kind="ascert", use_pure_tail=True)
    de_drop50 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_asc,
                                  lambda a, S: (MOD.apply_ascertainment_drop(a, S, 0.50)["arrivals"], slice(S + 14, S + 42)),
                                  lambda S: slice(S, S + 42), shock_kind="ascert", use_pure_tail=True)
    de_drop70 = _eval_episode_set([tri_de["arrivals"]], dow, [tri_de["y_final"]], [w_nat], starts_asc,
                                  lambda a, S: (MOD.apply_ascertainment_drop(a, S, 0.30)["arrivals"], slice(S + 14, S + 42)),
                                  lambda S: slice(S, S + 42), shock_kind="ascert", use_pure_tail=True)

    starts_16 = [580, 690, 800, 910, 1020]
    st_arrs = [de16["arrivals"][i] for i in range(16)]
    st_yfin = [de16["y_final"][i] for i in range(16)]
    st_wws = [de16["ww_log_asof"][i] for i in range(16)]
    st16_fr14 = _eval_episode_set(st_arrs, dow, st_yfin, st_wws, starts_16,
                                  lambda a, S: (MOD.apply_reporting_freeze(a, S, 14, 0.0)["arrivals"], slice(S + 1, S + 15)),
                                  lambda S: slice(S, S + 14), shock_kind="freeze", freeze_len=14, use_pure_tail=True, mon_cfg=st_mon)
    st16_drop50 = _eval_episode_set(st_arrs, dow, st_yfin, st_wws, starts_16,
                                    lambda a, S: (MOD.apply_ascertainment_drop(a, S, 0.50)["arrivals"], slice(S + 14, S + 42)),
                                    lambda S: slice(S, S + 42), shock_kind="ascert", use_pure_tail=True, mon_cfg=st_mon)

    return {
        "de_normal_80p": _score_mask_from_res([r_de_80p], [m_base], "S_true"),
        "de_winter_80p": _score_mask_from_res([r_de_80p], [m_win], "S_true"),
        "de_holidays_80p": _score_mask_from_res([r_de_80p], [m_hol], "S_true"),
        "de_normal_s21": _score_mask_from_res([r_de_s21], [m_base], "S_obs_h"),
        "de_states16_normal_80p": _score_mask_from_res(r16_list, m16_all_l, "S_true"),
        "de_states16_winter_80p": _score_mask_from_res(r16_list, m16_win_l, "S_true"),
        "de_normal_diagnostics": _normal_monitor_diagnostics([r_de_80p], [m_base]),
        "de_states16_diagnostics": _normal_monitor_diagnostics(r16_list, m16_all_l),
        "de_freeze_starts_span": f"{dates[starts_de[0]]}..{dates[starts_de[-1]]}",
        "de_ascert_starts_span": f"{dates[starts_asc[0]]}..{dates[starts_asc[-1]]}",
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

    usa_fr2 = MOD.run_weekly_multisource_outage_suite(c19[0], ww[0], starts_us, outage_len_weeks=2, mode="freeze", pub_lag_weeks=1)
    usa_fr4 = MOD.run_weekly_multisource_outage_suite(c19[0], ww[0], starts_us, outage_len_weeks=4, mode="freeze", pub_lag_weeks=1)
    usa_d50 = MOD.run_weekly_multisource_outage_suite(c19[0], ww[0], starts_us, outage_len_weeks=4, mode="drop50", pub_lag_weeks=1)

    st_agg = {
        L: {arm: {"sq": [], "cov": [], "pb": [], "lre": [], "n": 0} for arm in ("CL-Hold", "WW-Only", "MS-Conformal", "Oracle-Switch")}
        for L in (2, 4)
    }
    st_betas = {2: [], 4: []}
    st_dets = {2: [], 4: []}
    for ji in range(1, len(jurs)):
        for L in (2, 4):
            res_j = MOD.run_weekly_multisource_outage_suite(c19[ji], ww[ji], starts_us, outage_len_weeks=L, mode="freeze", pub_lag_weeks=1)
            meta = res_j["_meta"]
            if meta["n_episodes"] > 0:
                st_betas[L].append(meta["mean_beta_hat"])
                st_dets[L].append(meta["detection_rate"])
            for arm in ("CL-Hold", "WW-Only", "MS-Conformal", "Oracle-Switch"):
                d = res_j[arm]
                if d["n"] > 0:
                    st_agg[L][arm]["sq"].append((d["rmse"] ** 2) * d["n"])
                    st_agg[L][arm]["cov"].append(d["coverage_90"] * d["n"])
                    st_agg[L][arm]["pb"].append(d["pinball_95"] * d["n"])
                    st_agg[L][arm]["lre"].append(d["log_ratio_err"] * d["n"])
                    st_agg[L][arm]["n"] += d["n"]
    states_pooled = {}
    for L in (2, 4):
        blk = {
            arm: {
                "rmse": float(math.sqrt(sum(v["sq"]) / max(v["n"], 1))),
                "coverage_90": float(sum(v["cov"]) / max(v["n"], 1)),
                "pinball_95": float(sum(v["pb"]) / max(v["n"], 1)),
                "log_ratio_err": float(sum(v["lre"]) / max(v["n"], 1)),
                "n": int(v["n"]),
            }
            for arm, v in st_agg[L].items()
        }
        blk["_meta"] = {
            "mean_beta_hat": float(np.mean(st_betas[L])) if st_betas[L] else 0.65,
            "detection_rate": float(np.mean(st_dets[L])) if st_dets[L] else 0.0,
        }
        states_pooled[f"freeze_{L}w"] = blk

    return {
        "n_jurisdictions": len(jurs),
        "n_weeks": int(len(us["weeks"])),
        "span": f"{us['weeks'][0]}..{us['weeks'][-1]}",
        "pub_lag_weeks": 1,
        "usa_freeze_2w": usa_fr2,
        "usa_freeze_4w": usa_fr4,
        "usa_drop_50": usa_d50,
        "us_17states_pooled": states_pooled,
    }


def run_suite3_multipathogen() -> dict:
    """Strictly causal cross-pathogen lead-lag correlation & 4-week outage bridging evaluation."""
    mp = DL.build_multipathogen_panel()
    us = DL.load_us_cdc_archive()
    out = {}

    series_list = []
    for p in DL.PATHOGENS:
        tr = mp["tracks"][p]
        valid = np.isfinite(tr["ww"]) & np.isfinite(tr["cl"])
        idx = np.where(valid)[0]
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        ww_i = np.log10(np.maximum(tr["ww"][i0:i1], 1.0))
        cl_i = np.maximum(tr["cl"][i0:i1], 0.0)
        series_list.append((p, str(tr["cl_name"][0]), tr["weeks"][i0:i1], ww_i, cl_i))

    us_ok = np.isfinite(us["c19_adm"][0]) & np.isfinite(us["ww_log10"][0])
    series_list.append((
        "US SARS-CoV-2",
        "US CDC NHSN COVID-19 weekly admissions",
        us["weeks"][us_ok],
        us["ww_log10"][0, us_ok],
        np.maximum(us["c19_adm"][0, us_ok], 0.0),
    ))

    for pname, cl_lbl, wks, ww_log, cl_raw in series_list:
        cl_log = np.log10(np.maximum(cl_raw, 1.0))
        xcorr = {}
        for L in range(-3, 5):
            if L >= 0:
                x, y = ww_log[: len(ww_log) - L], cl_log[L:]
            else:
                x, y = ww_log[-L:], cl_log[: len(cl_log) + L]
            m = np.isfinite(x) & np.isfinite(y)
            xcorr[f"lag_{L:+d}w"] = float(np.corrcoef(x[m], y[m])[0, 1]) if int(m.sum()) >= 10 else 0.0

        # Non-overlapping 4-week freeze test starts strictly past 62-week burn-in
        n_w = len(cl_raw)
        step = max(8, (n_w - 70) // 6)
        starts_p = list(range(62, n_w - 5, step))
        fr4 = MOD.run_weekly_multisource_outage_suite(cl_raw, ww_log, starts_p, outage_len_weeks=4, mode="freeze", pub_lag_weeks=1)
        out[pname] = {
            "span": f"{wks[0]}..{wks[-1]}",
            "n_weeks": int(n_w),
            "clinical_channel": cl_lbl,
            "xcorr": xcorr,
            "freeze_4w": fr4,
        }
    return out


def run_suite4_ablation_and_sensitivity() -> dict:
    tri_de = DL.load_clinical_triangle()
    ww_nat = DL.load_amelag()
    dates = tri_de["dates"]
    starts_de = [420, 490, 560, 630, 700, 770, 840, 910, 980, 1060]

    # 1. AMELAG publication-lag sensitivity (0..14d) on DE 14d freeze
    pub_lag_sens = {}
    for pl in (0, 4, 7, 10, 14):
        al = DL.align_ww_to_clinical(ww_nat["SARS-CoV-2"]["dates"], ww_nat["SARS-CoV-2"]["viruslast"], dates, pl)
        w_l = F.log10_load(al["ww_asof_value"])
        fr14 = _eval_episode_set([tri_de["arrivals"]], tri_de["dow"], [tri_de["y_final"]], [w_l], starts_de,
                                 lambda a, S: (MOD.apply_reporting_freeze(a, S, 14, 0.0)["arrivals"], slice(S + 1, S + 15)),
                                 lambda S: slice(S, S + 14), shock_kind="freeze", freeze_len=14, use_pure_tail=True)
        pub_lag_sens[f"lag_{pl}d"] = fr14["arms"]["MS-Conformal"]

    # 2. TRUE unclipped raw signed-increment DE 16-state check (consistent dead_gate=8.0)
    de16_raw = DL.load_de_16state_archive(raw_clinical=True)
    min_raw_arr = float(np.nanmin(de16_raw["arrivals"]))
    n_neg_cells = int(np.sum(de16_raw["arrivals"][np.isfinite(de16_raw["arrivals"])] < 0.0))
    if min_raw_arr >= 0.0:
        raise RuntimeError("Expected negative revisions in raw signed RKI 16-state archive!")

    m_16_base = np.asarray([(str(d) >= "2022-09-15") and (str(d) <= "2024-10-01") for d in dates], dtype=bool)
    st_mon = MOD.MonitorConfig(dead_gate=8.0)
    r16_raw, m16_raw = [], []
    for si in range(16):
        arr_r = de16_raw["arrivals"][si]
        cum_r = de16_raw["cum"][si]
        tri_s = {"arrivals": arr_r, "cum": cum_r, "y_obs_h": cum_r[:, -1].copy(), "y_final": de16_raw["y_final"][si], "dow": tri_de["dow"]}
        r16_raw.append(MOD.run_dualbank_suite(tri_s, de16_raw["ww_log_asof"][si], use_pure_tail=True, mon_cfg=st_mon, monotone_arrivals=False))
        m16_raw.append(m_16_base & np.isfinite(de16_raw["ww_log_asof"][si]))

    # 3. Exact deployed 5-bin B_ww(Delta) quantile diagnostics (0.75 * p_rel(beta_c) + 0.25 * bridge)
    al_def = DL.align_ww_to_clinical(ww_nat["SARS-CoV-2"]["dates"], ww_nat["SARS-CoV-2"]["viruslast"], dates, 7)
    w_def = F.log10_load(al_def["ww_asof_value"])
    res_base = MOD.run_dualbank_suite(tri_de, w_def, use_pure_tail=True)
    S_obs = res_base["targets"]["S_obs_h"]
    blend = res_base["ww_blend"]
    bridge = res_base["ww_bridge"]
    beta_tr = res_base["beta_tr"]
    w1_s = F.build_ww_features(w_def, 7, 14)["log_smooth"]
    bin_stats = {}
    for d in (2, 5, 10, 18, 30):
        errs_ww, errs_hd = [], []
        for t in range(120, 1150):
            if res_base["health"].state[t] != 0 or res_base["health"].state[t - d] != 0:
                continue
            if np.isfinite(S_obs[t]) and np.isfinite(blend[t - d]) and np.isfinite(w1_s[t]) and np.isfinite(w1_s[t - d]):
                dw = float(np.clip(w1_s[t] - w1_s[t - d], -1.2, 1.2))
                p_rel = float(blend[t - d]) * (10.0 ** (float(beta_tr[t]) * dw))
                p_ww = 0.75 * p_rel + 0.25 * float(bridge[t]) if (np.isfinite(bridge[t]) and bridge[t] > 0) else p_rel
                errs_ww.append(abs(math.log1p(S_obs[t]) - math.log1p(max(p_ww, 0.0))))
                errs_hd.append(abs(math.log1p(S_obs[t]) - math.log1p(max(float(blend[t - d]), 0.0))))
        bin_stats[f"delta_{d}d"] = {
            "n": int(len(errs_ww)),
            "q90_ww_anchor": float(np.quantile(errs_ww, 0.90)),
            "q90_flat_hold": float(np.quantile(errs_hd, 0.90)),
        }

    return {
        "pub_lag_sensitivity_14d_freeze": pub_lag_sens,
        "de_16state_raw_normal": _score_mask_from_res(r16_raw, m16_raw, "S_true"),
        "de_16state_raw_neg_cells": n_neg_cells,
        "de_16state_raw_min_arrival": min_raw_arr,
        "dualbank_horizon_bins": bin_stats,
        "de_normal_bank_q_mean": float(np.nanmean(res_base["arms"]["MS-Conformal"].extra["bank_q"][360:1275])),
    }


def make_all_figures(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.8, "axes.labelsize": 9.0})

    # Fig 1: Germany National DE Multi-Scenario Resilience (RMSE, LogError, Coverage across comparators)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=200)
    scens = [
        ("Normal\n(80+d)", s1["de_normal_80p"]),
        ("Holidays\n(Dec-Jan)", s1["de_holidays_80p"]),
        ("Freeze\n(5d r=0)", s1["de_freeze_5d"]["arms"]),
        ("Freeze\n(7d r=0)", s1["de_freeze_7d"]["arms"]),
        ("Freeze\n(14d r=0)", s1["de_freeze_14d"]["arms"]),
        ("-50%\nAscert.", s1["de_drop_50"]["arms"]),
    ]
    arms_p = ["CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-CL", "MS-Conformal"]
    cols = {"CL-7d": "#c0392b", "Emp-Roll(365)": "#8e44ad", "Freeze-Hold": "#d35400", "WW-CL": "#2980b9", "MS-Conformal": "#117864"}
    x = np.arange(len(scens))
    wb = 0.16
    for idx_m, (mkey, ylab, title) in enumerate([
        ("rmse", "RMSE (weekly hospitalizations)", "A. Point Accuracy Under Reporting Shocks"),
        ("log_ratio_err", "Mean |log(pred/true)|", "B. Trajectory Fidelity (Log Scale)"),
        ("cov_90", "90% Empirical Coverage (%)", "C. Dual-Bank Conformal Coverage"),
    ]):
        ax = axes[idx_m]
        for j, arm in enumerate(arms_p):
            vals = [100 * d[arm][mkey] if mkey == "cov_90" else d[arm][mkey] for _, d in scens]
            ax.bar(x + (j - 2) * wb, vals, width=wb, color=cols[arm], label=arm)
        if mkey == "cov_90":
            ax.axhline(90.0, color="#2c3e50", ls=":", lw=1.2)
            ax.set_ylim(0, 108)
        ax.set_xticks(x); ax.set_xticklabels([s for s, _ in scens], fontsize=7.8)
        ax.set_ylabel(ylab); ax.set_title(title, fontweight="bold"); ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=5, fontsize=8.0, frameon=True)
    fig.suptitle("Germany AMELAG + RKI COVID-19 Hospitalizations (80+d Finalized Truth)", fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_01_de_resilience.{ext}"))
    plt.close(fig)

    # Fig 2: 16 German States + US External CDC Replication (log scale Panel B so 17-state bars are clear!)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=200)
    st_sc = [("16 St. Normal", s1["de_states16_normal_80p"]), ("16 St. 14d Freeze", s1["de_states16_freeze_14d"]["arms"]), ("16 St. -50% Drop", s1["de_states16_drop_50"]["arms"])]
    xs = np.arange(3); w2 = 0.21
    for j, arm in enumerate(["CL-7d", "Emp-Roll(365)", "Freeze-Hold", "MS-Conformal"]):
        axes[0].bar(xs + (j - 1.5) * w2, [d[arm]["log_ratio_err"] for _, d in st_sc], width=w2, color=cols[arm], label=arm)
    axes[0].set_xticks(xs); axes[0].set_xticklabels([s for s, _ in st_sc], fontsize=8.0)
    axes[0].set_ylabel("Mean |log(pred/true)|"); axes[0].set_title("A. All 16 German States (80+d)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=7.0, loc="upper right")

    us_sc = [("USA 2w Frz", s2["usa_freeze_2w"]), ("USA 4w Frz", s2["usa_freeze_4w"]), ("USA -50%", s2["usa_drop_50"]), ("17 St. 4w Frz", s2["us_17states_pooled"]["freeze_4w"])]
    xu = np.arange(4); w3 = 0.21
    ucols = {"CL-Hold": "#c0392b", "WW-Only": "#2980b9", "MS-Conformal": "#117864", "Oracle-Switch": "#566573"}
    for j, arm in enumerate(["CL-Hold", "WW-Only", "MS-Conformal", "Oracle-Switch"]):
        axes[1].bar(xu + (j - 1.5) * w3, [d[arm]["rmse"] for _, d in us_sc], width=w3, color=ucols[arm], label=arm)
        axes[2].bar(xu + (j - 1.5) * w3, [100 * d[arm]["coverage_90"] for _, d in us_sc], width=w3, color=ucols[arm], label=arm)
    axes[1].set_yscale("log")
    axes[1].set_xticks(xu); axes[1].set_xticklabels([s for s, _ in us_sc], fontsize=7.8)
    axes[1].set_ylabel("RMSE (log scale, weekly admissions)"); axes[1].set_title("B. US CDC NWSS+NHSN Accuracy (Log RMSE)", fontweight="bold")
    axes[1].grid(axis="y", which="both", alpha=0.25); axes[1].legend(fontsize=6.8, loc="upper right")
    axes[2].axhline(90.0, color="#2c3e50", ls=":", lw=1.2)
    axes[2].set_ylim(0, 108)
    axes[2].set_xticks(xu); axes[2].set_xticklabels([s for s, _ in us_sc], fontsize=7.8)
    axes[2].set_ylabel("90% Empirical Coverage (%)"); axes[2].set_title("C. US Dual-Bank Coverage", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle("External Cross-Jurisdiction & Cross-Country Replication (16 German States + USA CDC, 1w Lag)", fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_02_cross_country.{ext}"))
    plt.close(fig)

    # Fig 3: Multi-Pathogen Cross-Correlation & Causal 4-Week Freeze Bridging
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=200)
    lags = list(range(-3, 5))
    pcols = {"SARS-CoV-2": "#117864", "Influenza A+B": "#2980b9", "RSV A/B": "#d35400", "US SARS-CoV-2": "#8e44ad"}
    for pn, col in pcols.items():
        xc = [s3[pn]["xcorr"][f"lag_{L:+d}w"] for L in lags]
        bhat = s3[pn]["freeze_4w"]["_meta"]["mean_beta_hat"]
        axes[0].plot(lags, xc, "o-", color=col, lw=2.0, ms=4.5, label=rf"{pn} ($\hat{{\beta}}={bhat:.2f}$)")
    axes[0].axvline(0, color="#566573", ls=":", lw=1.1)
    axes[0].set_title(r"A. Wastewater-to-Clinical Cross-Correlation ($L>0$: WW Leads)", fontweight="bold")
    axes[0].set_xlabel(r"Lag $L$ in weeks ($+ = $ WW leads clinical)")
    axes[0].set_ylabel(r"$\log_{10}$ level Pearson correlation")
    axes[0].grid(alpha=0.25); axes[0].legend(fontsize=7.6)

    pnames = list(pcols.keys())
    xp = np.arange(len(pnames)); w4 = 0.24
    for j, (cn, cc) in enumerate([("CL-Hold", "#c0392b"), ("WW-Only", "#2980b9"), ("MS-Conformal", "#117864")]):
        # Normalized to CL-Hold RMSE (= 1.0) so heterogeneous scales across pathogens compare cleanly
        vals = [s3[pn]["freeze_4w"][cn]["rmse"] / max(s3[pn]["freeze_4w"]["CL-Hold"]["rmse"], 1e-9) for pn in pnames]
        axes[1].bar(xp + (j - 1) * w4, vals, width=w4, color=cc, label=cn)
    axes[1].axhline(1.0, color="#2c3e50", ls=":", lw=1.1)
    axes[1].set_yscale("log")
    axes[1].set_xticks(xp); axes[1].set_xticklabels(["DE COVID\n(Hosp)", "DE Flu\n(IfSG)", "DE RSV\n(ARE 0-4)", "US COVID\n(NHSN)"], fontsize=8.0)
    axes[1].set_ylabel(r"Relative RMSE vs. $\mathtt{CL\text{-}Hold}$ (log scale, 4w freeze)")
    axes[1].set_title("B. 4-Week Freeze Bridging Accuracy (1w Lag, Causal Monitor)", fontweight="bold")
    axes[1].grid(axis="y", which="both", alpha=0.25); axes[1].legend(fontsize=7.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_03_multipathogen_lag.{ext}"))
    plt.close(fig)

    # Fig 4: 5-Bin Dual-Bank Horizon Calibration & Publication-Lag Sensitivity (0-based RMSE axis)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=200)
    bs = s4["dualbank_horizon_bins"]
    ds = [2, 5, 10, 18, 30]
    xb = np.arange(len(ds)); wb = 0.30
    axes[0].bar(xb - wb / 2, [bs[f"delta_{d}d"]["q90_flat_hold"] for d in ds], width=wb, color="#d35400", label=r"Flat-Hold error $q_{90}(\Delta)$")
    axes[0].bar(xb + wb / 2, [bs[f"delta_{d}d"]["q90_ww_anchor"] for d in ds], width=wb, color="#117864", label=r"WW-Anchor error $q_{90}(\Delta)$")
    axes[0].set_xticks(xb); axes[0].set_xticklabels([rf"$\Delta={d}$d" for d in ds])
    axes[0].set_ylabel("Causal 90% log-error radius")
    axes[0].set_title(r"A. Dual-Bank Horizon Error Calibration $\mathcal{B}_{\mathrm{ww}}(\Delta)$", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=7.8, loc="upper left")

    pls = [0, 4, 7, 10, 14]
    ps_s = s4["pub_lag_sensitivity_14d_freeze"]
    rmses_pl = [ps_s[f"lag_{pl}d"]["rmse"] for pl in pls]
    covs_pl = [100 * ps_s[f"lag_{pl}d"]["cov_90"] for pl in pls]
    ax_p = axes[1]
    ax_p2 = ax_p.twinx()
    l1 = ax_p.plot(pls, rmses_pl, "s-", color="#117864", lw=2.0, label="MS-Conformal RMSE (14d freeze)")
    l2 = ax_p2.plot(pls, covs_pl, "o--", color="#2980b9", lw=1.8, label="90% Coverage (%)")
    ax_p.set_xlabel("AMELAG Wastewater publication lag (days)")
    ax_p.set_xticks([0, 4, 7, 10, 14])
    ax_p.set_ylabel("RMSE during 14d clinical freeze", color="#117864")
    ax_p.set_ylim(0, max(rmses_pl) * 1.28)
    ax_p2.set_ylabel("Empirical 90% coverage (%)", color="#2980b9")
    ax_p2.set_ylim(0, 106)
    ax_p.set_title("B. Wastewater Publication-Lag Sensitivity", fontweight="bold")
    ax_p.grid(alpha=0.25)
    lns = l1 + l2; labs = [l.get_label() for l in lns]
    ax_p.legend(lns, labs, fontsize=7.6, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_04_dualbank_publag.{ext}"))
    plt.close(fig)

    # Fig 5: 3-Panel Ascertainment Collapse Step-Drop Sweep (-30%, -50%, -70%) including rho_hat!
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=200)
    drops = [("drop_30", "-30%", 0.70), ("drop_50", "-50%", 0.50), ("drop_70", "-70%", 0.30)]
    xd = np.arange(3); wd = 0.25
    for j, arm in enumerate(["CL-7d", "Emp-Roll(365)", "MS-Conformal"]):
        axes[0].bar(xd + (j - 1) * wd, [s1[f"de_{k}"]["arms"][arm]["rmse"] for k, _, _ in drops], width=wd, color=cols[arm], label=arm)
        axes[1].bar(xd + (j - 1) * wd, [100 * s1[f"de_{k}"]["arms"][arm]["cov_90"] for k, _, _ in drops], width=wd, color=cols[arm], label=arm)
    axes[1].axhline(90.0, color="#2c3e50", ls=":", lw=1.2)
    axes[1].set_ylim(0, 108)
    for ax in (axes[0], axes[1]):
        ax.set_xticks(xd); ax.set_xticklabels([lbl for _, lbl, _ in drops])
        ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.3, loc="upper left")
    axes[0].set_ylabel("RMSE (weekly hospitalizations)"); axes[0].set_title("A. Point Accuracy Under Drops", fontweight="bold")
    axes[1].set_ylabel("90% Empirical Coverage (%)"); axes[1].set_title("B. Coverage Rescue Across Collapses", fontweight="bold")

    # Panel C: Ground-Truth rho vs Estimated median rho_hat
    true_rhos = [tr for _, _, tr in drops]
    est_rhos = [s1[f"de_{k}"]["median_rho_hat"] for k, _, _ in drops]
    axes[2].bar(xd - 0.16, true_rhos, width=0.32, color="#566573", label=r"True factor $\rho$")
    axes[2].bar(xd + 0.16, est_rhos, width=0.32, color="#117864", label=r"Estimated median $\hat{\rho}$")
    axes[2].set_xticks(xd); axes[2].set_xticklabels([lbl for _, lbl, _ in drops])
    axes[2].set_ylim(0, 0.90)
    axes[2].set_ylabel("Ascertainment completeness ratio")
    axes[2].set_title(r"C. Completeness Factor ($\hat{\rho}$) Verification", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25); axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig_05_ascertainment_sweep.{ext}"))
    plt.close(fig)


def make_all_tables(s1: dict, s2: dict, s3: dict, s4: dict) -> None:
    os.makedirs(TAB_DIR, exist_ok=True)

    # Table 1: DE Main Table
    t1 = [
        r"\begin{table}[!tbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\caption{Germany AMELAG wastewater + RKI COVID-19 hospitalization evaluation against NaN-free $80{+}$d finalized totals ($S_c^{80+}$): normal operations, winter/holiday periods, $r=0$ reporting freezes ($5$/$7$/$14$\,d), and $-50\%$ ascertainment collapse. Each cell reports $90\%$ coverage (RMSE / log-ratio error).}",
        r"\label{tab:de_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Panel & Regime & \texttt{CL-7d} & \texttt{Emp-Roll(365)} & \texttt{Freeze-Hold} & \texttt{WW-Only} & \texttt{WW-CL} & \texttt{MS-Conformal} \\",
        r"\midrule",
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
            f"{100*blk[a]['cov_90']:.1f}\\% ({blk[a]['rmse']:,.0f}/{blk[a]['log_ratio_err']:.2f})".replace(",", "{,}")
            for a in ("CL-7d", "Emp-Roll(365)", "Freeze-Hold", "WW-Only", "WW-CL", "MS-Conformal")
        ]
        t1.append(f"{pan} & {reg} & " + " & ".join(cells) + r" \\")
        if reg in ("Real holidays (Dec--Jan)", "$-50\%$ Ascertainment (8 eps)"):
            t1.append(r"\addlinespace")
    t1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_1_de_main.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t1) + "\n")

    # Table 2: US External Replication (Causal weekly monitor + Oracle-Switch, 1w NWSS lag)
    t2 = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
        r"\caption{External United States replication (CDC NWSS SARS-CoV-2 wastewater at $1$\,w publication lag + CDC NHSN weekly hospital admissions, $2022$--$2026$, $257$ weeks) across National \texttt{USA} and $17$ pooled states. Cells report $90\%$ coverage (RMSE / log-ratio error).}",
        r"\label{tab:us_external}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
        r"US Panel & Outage Scenario & \texttt{CL-Hold} & \texttt{WW-Only} & \texttt{MS-Conformal} & \texttt{Oracle-Switch} \\", r"\midrule",
    ]
    for pan, sc, blk in [
        ("USA National", "2w Freeze ($r=0$)", s2["usa_freeze_2w"]),
        ("USA National", "4w Freeze ($r=0$)", s2["usa_freeze_4w"]),
        ("USA National", "$-50\%$ Ascertainment", s2["usa_drop_50"]),
        ("17 US States", "2w Freeze (pooled)", s2["us_17states_pooled"]["freeze_2w"]),
        ("17 US States", "4w Freeze (pooled)", s2["us_17states_pooled"]["freeze_4w"]),
    ]:
        cs = [
            f"{100*blk[a]['coverage_90']:.1f}\\% ({blk[a]['rmse']:,.0f}/{blk[a]['log_ratio_err']:.2f})".replace(",", "{,}")
            for a in ("CL-Hold", "WW-Only", "MS-Conformal", "Oracle-Switch")
        ]
        t2.append(f"{pan} & {sc} & " + " & ".join(cs) + r" \\")
    t2 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_2_us_external.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t2) + "\n")

    # Table 3: Multi-Pathogen Cross-Correlation & Causal 4-Week Freeze Bridging
    t3 = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
        r"\caption{Multi-pathogen wastewater-clinical lead profiles and causal $4$-week clinical freeze bridging ($1$\,w wastewater lag, zero in-sample tuning) across German \texttt{SARS-CoV-2}, \texttt{Influenza A+B}, \texttt{RSV A/B}, and US \texttt{SARS-CoV-2}. Forecast cells report $90\%$ coverage (RMSE / log-ratio error).}",
        r"\label{tab:multipathogen}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
        r"Pathogen (Span) & Clinical Stream & XCorr ($-2/0/{+}2$w) & \texttt{CL-Hold} & \texttt{WW-Only} & \texttt{MS-Conformal} & \texttt{Oracle-Switch} & Mean $\hat{\beta}$ \\", r"\midrule",
    ]
    ch_labels = {
        "SARS-CoV-2": "RKI COVID-19 hospitalizations",
        "Influenza A+B": "RKI IfSG influenza cases",
        "RSV A/B": "RKI ARE visits (ages 0--4)",
        "US SARS-CoV-2": "US CDC NHSN admissions",
    }
    for pn in ("SARS-CoV-2", "Influenza A+B", "RSV A/B", "US SARS-CoV-2"):
        d = s3[pn]
        xc = d["xcorr"]
        fr = d["freeze_4w"]
        bhat = fr["_meta"]["mean_beta_hat"]
        cs = [
            f"{100*fr[a]['coverage_90']:.1f}\\% ({fr[a]['rmse']:,.0f}/{fr[a]['log_ratio_err']:.2f})".replace(",", "{,}")
            for a in ("CL-Hold", "WW-Only", "MS-Conformal", "Oracle-Switch")
        ]
        t3.append(
            f"{pn} ({d['span']}) & {ch_labels[pn]} & {xc['lag_-2w']:.2f}/{xc['lag_+0w']:.2f}/{xc['lag_+2w']:.2f} & "
            + " & ".join(cs) + f" & {bhat:.2f} \\\\"
        )
    t3 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_3_multipathogen.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t3) + "\n")

    # Table 4: Oracle Comparison, Ascertainment Severity Sweep & Clean Detection Attribution
    t4 = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.8pt}",
        r"\caption{Monitor detection attribution ($s_c=1$ vs.\ $s_c=2$, median lag, recovered $\hat{\rho}$), \texttt{Oracle-Switch} comparison, and ascertainment collapse sweep on National DE ($80{+}$d finalized truth). Arm cells show $90\%$ coverage (RMSE).}",
        r"\label{tab:oracle_ascert}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Shock Regime & Det.\ Rate ($s_1/s_2$, Lag / $\hat{\rho}$) & \texttt{CL-7d} & \texttt{MS-Conformal} & \texttt{Oracle-Switch} & \texttt{MS} Pinball95 \\", r"\midrule",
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
        lag_s = f"{blk['median_detect_lag_days']:.0f}d" if blk["median_detect_lag_days"] >= 0 else "--"
        rho_s = f"{blk['median_rho_hat']:.2f}" if "Ascertainment" in lbl else "--"
        st_str = f"{blk['n_state1_episodes']}/{blk['n_state2_episodes']}"
        ca, ma, oa = blk["arms"]["CL-7d"], blk["arms"]["MS-Conformal"], blk["arms"]["Oracle-Switch"]
        t4.append(
            f"{lbl} & {100*blk['detection_rate']:.0f}\\% ({st_str}, {lag_s} / {rho_s}) & "
            + f"{100*ca['cov_90']:.1f}\\% ({ca['rmse']:,.0f}) & ".replace(",", "{,}")
            + f"{100*ma['cov_90']:.1f}\\% ({ma['rmse']:,.0f}) & ".replace(",", "{,}")
            + f"{100*oa['cov_90']:.1f}\\% ({oa['rmse']:,.0f}) & ".replace(",", "{,}")
            + f"{ma['pinball_raw95']:,.1f} \\\\".replace(",", "{,}")
        )
    t4 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_4_oracle_ascert.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(t4) + "\n")

    # Table S1: Comprehensive positioning against 2024-2026 conformal & epidemiology literature
    s1_tab = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
        r"\caption{Comparison against related multi-source conformal, switching conformal, delayed-feedback ACI, and epidemiological nowcasting literature.}",
        r"\label{tab:s1_related}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
        r"Work & Data Structure & Delayed Right-Truncation & Outage / Freeze Bank & Multi-Country Empirical \\", r"\midrule",
        r"H\"ohle \& an der Heiden (2014) & Single clinical triangle & Yes (Bayesian) & No & Germany \\",
        r"Peccia (2020) / Huisman (2022) & Wastewater RNA $\to R_t$ & No conformal intervals & Point correlation & Local \\",
        r"Gibbs \& Cand\`es (2021, 2024) & General non-exchangeable & No ($H=0$) & Single conformal bank & Benchmark \\",
        r"Liu et al.\ (ICML 2024) & Cross-sectional multi-source & No (i.i.d.\ cross-section) & Static weighting & Synthetic / clinical \\",
        r"Lu et al.\ (2025) $\mathrm{DS}^3\mathrm{M}$ & Single-stream switching SSM & No ($H=0$) & Single ACI wrapper & Generic TS \\",
        r"Ma et al.\ (2026) \texttt{ABF-T-GLCP} & Multivariate gated TS & No ($H=0$) & No clinical outage bank & Generic TS \\",
        r"El Halabi \& Brandt (2026) & Delayed single stream & Fixed $\tau$-step & Blind during outage & Synthetic / energy \\",
        r"\textbf{MS-Conformal (ours)} & \textbf{Raw WW + Clinical triangle} & \textbf{Yes ($H$-day + PureTail)} & \textbf{Yes ($\mathcal{B}_{\mathrm{ww}}(\Delta)$ + CUSUM)} & \textbf{DE (Nat.+16 St.) \& US (Nat.+17 St.)} \\",
        r"\bottomrule", r"\end{tabular}}", r"\end{table}",
    ]
    with open(os.path.join(TAB_DIR, "table_s1_related_work.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s1_tab) + "\n")

    # Table S2: Pub-lag & 5-bin horizon calibration
    s2_tab = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Sensitivity to AMELAG publication lag ($0$--$14$\,d during 14d clinical freeze) and causal $5$-bin Dual-Bank horizon residual quantiles ($\mathcal{B}_{\mathrm{ww}}(\Delta)$ vs.\ flat hold).}",
        r"\label{tab:s2_publag}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Sensitivity Setting & 90\% Coverage & RMSE / Flat-Hold $q_{90}$ & Log Error / WW-Anchor $q_{90}$ \\", r"\midrule",
    ]
    for pl in (0, 4, 7, 10, 14):
        v = s4["pub_lag_sensitivity_14d_freeze"][f"lag_{pl}d"]
        rm_s = f"{v['rmse']:,.1f}".replace(",", "{,}")
        s2_tab.append(f"Pub lag ${pl}$\\,d (14d freeze) & {100*v['cov_90']:.1f}\\% & {rm_s} & {v['log_ratio_err']:.3f} \\\\")
    s2_tab.append(r"\midrule")
    for d in (2, 5, 10, 18, 30):
        b = s4["dualbank_horizon_bins"][f"delta_{d}d"]
        s2_tab.append(f"Horizon bin $\\Delta={d}$\,d & Nominal 90\\% & {b['q90_flat_hold']:.3f} & {b['q90_ww_anchor']:.3f} \\\\")
    s2_tab += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s2_publag_bins.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s2_tab) + "\n")

    # Table S3: S^(21) vs S^(80+) & TRUE unclipped raw signed-increment 16-state check
    s3_tab = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
        r"\caption{Target-scale comparison ($S_c^{(21)}$ vs.\ $S_c^{80+}$) and unclipped raw signed-increment $16$-state RKI check (retaining all " + f"{s4['de_16state_raw_neg_cells']:,}".replace(",", "{,}") + r" negative downward revision cells, min $" + f"{s4['de_16state_raw_min_arrival']:.0f}" + r"$) under normal operations ($2022$--$2024$). Cells show $90\%$ coverage (RMSE).}",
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
            f"{lbl} & "
            + f"{100*blk['CL-7d']['cov_90']:.1f}\\% ({blk['CL-7d']['rmse']:,.0f}) & ".replace(",", "{,}")
            + f"{100*blk['Emp-Roll(365)']['cov_90']:.1f}\\% ({blk['Emp-Roll(365)']['rmse']:,.0f}) & ".replace(",", "{,}")
            + f"{100*blk['WW-CL']['cov_90']:.1f}\\% ({blk['WW-CL']['rmse']:,.0f}) & ".replace(",", "{,}")
            + f"{100*blk['MS-Conformal']['cov_90']:.1f}\\% ({blk['MS-Conformal']['rmse']:,.0f}) \\\\".replace(",", "{,}")
        )
    s3_tab += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(TAB_DIR, "table_s3_target_raw.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(s3_tab) + "\n")

    # Table S4: Gap-aware circular block CIs (normal/holidays) + Episode-clustered CIs (shocks!)
    def _fmt_ci(ci: dict) -> str:
        if ci.get("insufficient_span") or ci.get("ci_lo") is None:
            return "--"
        return f"${ci['mean']:+.4f}$ $[{ci['ci_lo']:+.4f},\\,{ci['ci_hi']:+.4f}]$"

    s4_tab = [
        r"\begin{table}[!tbp]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
        r"\caption{Nominal $95\%$ paired bootstrap CIs ($\Delta\mathrm{pb}_{95} = \mathrm{MS} - \mathrm{Ref}$ in log Pinball-95; negative favors \texttt{MS-Conformal}): gap-aware circular block CIs ($28$\,d / $84$\,d) on continuous regimes and episode-clustered CIs on freezes and collapses. Dashes indicate contiguous spans shorter than the block length ($28$\,d / $84$\,d) or rows evaluated via episode-clustered CIs.}",
        r"\label{tab:s4_block_cis}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
        r"Panel / Regime & Pair ($\Delta$ Log Pinball-95) & 28d Block / Clustered CI & 84d Block CI \\", r"\midrule",
    ]
    for pan, blk in [
        ("Nat.\\ DE Normal ($S^{80+}$)", s1["de_normal_80p"]["_paired_cis"]),
        ("Nat.\\ DE Holidays ($S^{80+}$)", s1["de_holidays_80p"]["_paired_cis"]),
        ("16 States Normal ($S^{80+}$)", s1["de_states16_normal_80p"]["_paired_cis"]),
    ]:
        for cmp_k, clbl in [("ms_vs_CL-7d", "MS$-$CL-7d"), ("ms_vs_Emp-Roll(365)", "MS$-$EmpRoll(365)"), ("ms_vs_WW-Only", "MS$-$WW-Only")]:
            s4_tab.append(f"{pan} & {clbl} & {_fmt_ci(blk[cmp_k]['pb95_28d'])} & {_fmt_ci(blk[cmp_k]['pb95_84d'])} \\\\")
    s4_tab.append(r"\midrule")
    for pan, blk in [
        ("Nat.\\ DE 14d Freeze (10 clusters)", s1["de_freeze_14d"]["clustered_cis"]),
        ("Nat.\\ DE $-50\%$ Drop (8 clusters)", s1["de_drop_50"]["clustered_cis"]),
        ("16 States 14d Freeze (5 clusters)", s1["de_states16_freeze_14d"]["clustered_cis"]),
        ("16 States $-50\%$ Drop (5 clusters)", s1["de_states16_drop_50"]["clustered_cis"]),
    ]:
        for cmp_k, clbl in [("ms_vs_CL-7d", "MS$-$CL-7d"), ("ms_vs_Emp-Roll(365)", "MS$-$EmpRoll(365)"), ("ms_vs_Freeze-Hold", "MS$-$FreezeHold")]:
            s4_tab.append(f"{pan} & {clbl} & {_fmt_ci(blk[cmp_k]['pb95_clustered'])} & -- \\\\")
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
    print("[Suite 2/4] US CDC NWSS + NHSN External Replication (USA + 17 States, 1w Lag)...", flush=True)
    s2 = run_suite2_us_external()
    print("[Suite 3/4] Multi-Pathogen Lead-Lag Profiles & 4w Freeze Bridging...", flush=True)
    s3 = run_suite3_multipathogen()
    print("[Suite 4/4] Ablation, Unclipped Raw Signed 16-State Check, & Pub-Lag Sensitivity...", flush=True)
    s4 = run_suite4_ablation_and_sensitivity()

    make_all_figures(s1, s2, s3, s4)
    make_all_tables(s1, s2, s3, s4)

    with open(res_path, "w", encoding="utf-8") as f:
        json.dump({"suite1_de": s1, "suite2_us": s2, "suite3_multipathogen": s3, "suite4_ablation": s4, "seconds": time.perf_counter() - t0}, f, indent=2)

    print("\n=== FORMAL EXPERIMENT SUMMARY ===")
    print(f"Normal False-Switch: DE Nat={100*s1['de_normal_diagnostics']['false_switch_rate']:.2f}%, DE 16-St={100*s1['de_states16_diagnostics']['false_switch_rate']:.2f}%")
    for lbl, blk in [
        ("DE Nat Normal (80+d)", s1["de_normal_80p"]),
        ("DE Nat 14d Freeze", s1["de_freeze_14d"]["arms"]),
        ("DE Nat -50% Drop", s1["de_drop_50"]["arms"]),
        ("DE Nat -70% Drop", s1["de_drop_70"]["arms"]),
        ("DE 16-State Normal", s1["de_states16_normal_80p"]),
        ("DE 16-State 14d Freeze", s1["de_states16_freeze_14d"]["arms"]),
        ("DE 16-State -50% Drop", s1["de_states16_drop_50"]["arms"]),
    ]:
        print(f"[{lbl}] CL={100*blk['CL-7d']['cov_90']:.1f}%/{blk['CL-7d']['rmse']:.0f} | ER365={100*blk['Emp-Roll(365)']['cov_90']:.1f}%/{blk['Emp-Roll(365)']['rmse']:.0f} | Hold={100*blk['Freeze-Hold']['cov_90']:.1f}%/{blk['Freeze-Hold']['rmse']:.0f} | WWCL={100*blk['WW-CL']['cov_90']:.1f}%/{blk['WW-CL']['rmse']:.0f} | MS={100*blk['MS-Conformal']['cov_90']:.1f}%/{blk['MS-Conformal']['rmse']:.0f}")
    print(f"[US USA 4w Freeze] CL-Hold={100*s2['usa_freeze_4w']['CL-Hold']['coverage_90']:.1f}%/{s2['usa_freeze_4w']['CL-Hold']['rmse']:.0f} | MS={100*s2['usa_freeze_4w']['MS-Conformal']['coverage_90']:.1f}%/{s2['usa_freeze_4w']['MS-Conformal']['rmse']:.0f}")
    print(f"[US USA -50% Drop] CL-Hold={100*s2['usa_drop_50']['CL-Hold']['coverage_90']:.1f}%/{s2['usa_drop_50']['CL-Hold']['rmse']:.0f} | MS={100*s2['usa_drop_50']['MS-Conformal']['coverage_90']:.1f}%/{s2['usa_drop_50']['MS-Conformal']['rmse']:.0f}")
    print(f"Completed in {time.perf_counter() - t0:.1f}s -> {res_path}")


if __name__ == "__main__":
    main()
