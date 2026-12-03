#!/usr/bin/env python3
"""
Route-3 Comprehensive Benchmark (`multisource-ww-surveillance`):
  - Writes SHA-256 `data/data_manifest.json`
  - Module A: Freeze-Resilient Wastewater + Clinical Conformal Fusion on aligned German
    COVID-19 hospitalizations (`2022-03..2024-11`):
      (i)  Unperturbed aligned period & winter waves
      (ii) Real Dec 20 - Jan 10 holidays (`2022/23`, `2023/24`)
      (iii) Controlled `r=0` clinical reporting freezes (L = 5, 7, 14 days across 12 start dates)
      (iv) Controlled `-50%` clinical ascertainment collapse (28d post-drop across 8 start dates)
  - Module B: Multi-Pathogen Quickest Resurgence Detection (`CL-CUSUM`, `WW-CUSUM`, `MS-CUSUM`)
    across ALL real German waves of SARS-CoV-2, Influenza A+B, and RSV A/B (matched false-alarm rate).
  - Generates `results/multisource_results.json`, `results/fig_ww_freeze_resilience.png`,
    and `results/fig_multipathogen_leadtime.png`.
"""
from __future__ import annotations

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(THIS_DIR)
DATA_DIR = os.path.join(PROJ_DIR, "data")
RES_DIR = os.path.join(PROJ_DIR, "results")
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

import data_loader as DL  # noqa: E402
import metrics as M  # noqa: E402
import models as MOD  # noqa: E402
import ww_features as F  # noqa: E402


def write_manifest() -> dict:
    files = [
        "amelag_aggregierte_kurve.tsv",
        "Aktuell_Deutschland_COVID-19-Hospitalisierungen.csv",
        "IfSG_Influenzafaelle.tsv",
        "ARE-Konsultationsinzidenz.tsv",
    ]
    man = {"datasets": {}}
    for fn in files:
        p = os.path.join(DATA_DIR, fn)
        man["datasets"][fn] = {"file": f"data/{fn}", "sha256": DL.sha256_file(p), "bytes": os.path.getsize(p)}
    with open(os.path.join(DATA_DIR, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    return man


def run_module_a_suite() -> dict:
    tri = DL.load_clinical_triangle()
    ww = DL.load_amelag()
    al = DL.align_ww_to_clinical(ww["SARS-CoV-2"]["dates"], ww["SARS-CoV-2"]["viruslast"], tri["dates"], 7)
    w_log = F.log10_load(al["ww_asof_value"])
    dates = tri["dates"]
    n = len(dates)
    cfg = MOD.ModuleAConfig()

    # Baseline aligned window (where AMELAG & NaN-free 80+d truth overlap: 2022-03-09 .. 2024-10-01)
    valid_truth = np.isfinite(MOD.build_nowcast_targets(tri)["S_true"])
    m_all = np.asarray([(str(d) >= "2022-04-15") and (str(d) <= "2024-10-01") for d in dates]) & valid_truth & np.isfinite(w_log)
    m_hol = np.asarray([((str(d)[5:] >= "12-20") or (str(d)[5:] <= "01-10")) and (str(d) >= "2022-04-15") and (str(d) <= "2024-10-01") for d in dates]) & valid_truth & np.isfinite(w_log)

    r_base = MOD.run_module_a(tri, w_log, cfg)
    out = {
        "normal_2022_2024": MOD.evaluate_arms(r_base, m_all),
        "real_holidays": MOD.evaluate_arms(r_base, m_hol),
        "normal_switches": int(len(r_base["switch_history"])),
        "normal_state_counts": np.bincount(r_base["health"].state, minlength=3).tolist(),
        "freezes": {},
        "ascertainment_drop": {},
    }

    # Controlled r=0 clinical reporting freezes (L = 5, 7, 14) across 10 aligned dates (2022-05 .. 2024-08)
    starts_fr = [420, 490, 560, 630, 700, 770, 840, 910, 980, 1060]
    for L in (5, 7, 14):
        agg = {arm: {"err_sq": [], "cov": [], "pb95": [], "pb_avg": [], "abs_log": []} for arm in ("CL-7d", "WW-CL", "MS-ET-ACI")}
        det_lags = []
        for S in starts_fr:
            pert = MOD.apply_reporting_freeze(tri["arrivals"], S, L, retention=0.0)
            tri_f = dict(tri)
            tri_f["arrivals"] = pert["arrivals"]
            tri_f["cum"] = np.cumsum(pert["arrivals"], axis=1)
            rf = MOD.run_module_a(tri_f, w_log, cfg)
            sl = slice(S + 1, S + L + 1)
            truth_sl = rf["targets"]["S_true"][sl]
            # First freeze transition into state == 1 within [S, S + L + 3]
            h_idx = np.where((rf["health"].state[S : S + L + 3] == 1))[0]
            if h_idx.size > 0:
                det_lags.append(int(h_idx[0]))
            for arm_name, arm in rf["arms"].items():
                p = arm.point[sl]
                hi = arm.hi[sl]
                lo = arm.lo[sl]
                ok = np.isfinite(truth_sl) & np.isfinite(p) & np.isfinite(hi)
                agg[arm_name]["err_sq"].extend(((p[ok] - truth_sl[ok]) ** 2).tolist())
                agg[arm_name]["cov"].extend(((truth_sl[ok] >= lo[ok]) & (truth_sl[ok] <= hi[ok])).tolist())
                d95 = truth_sl[ok] - hi[ok]
                agg[arm_name]["pb95"].extend(np.maximum(0.95 * d95, -0.05 * d95).tolist())
                agg[arm_name]["abs_log"].extend(np.abs(np.log((p[ok] + 1.0) / (truth_sl[ok] + 1.0))).tolist())
        out["freezes"][f"L_{L}"] = {
            "detection_rate": float(len(det_lags) / len(starts_fr)),
            "median_lag_days": float(np.median(det_lags)) if det_lags else None,
            "arms": {
                a: {
                    "rmse": float(np.sqrt(np.mean(v["err_sq"]))),
                    "coverage_90": float(np.mean(v["cov"])),
                    "pinball_95": float(np.mean(v["pb95"])),
                    "log_ratio_err": float(np.mean(v["abs_log"])),
                    "n_obs": int(len(v["cov"])),
                }
                for a, v in agg.items()
            },
        }

    # Controlled -50% clinical ascertainment drop across 8 start dates
    starts_asc = [500, 580, 660, 740, 820, 900, 980, 1050]
    agg_a = {arm: {"err_sq": [], "cov": [], "pb95": [], "abs_log": []} for arm in ("CL-7d", "WW-CL", "MS-ET-ACI")}
    for S in starts_asc:
        pert = MOD.apply_ascertainment_drop(tri["arrivals"], S, factor=0.50)
        tri_a = dict(tri)
        tri_a["arrivals"] = pert["arrivals"]
        tri_a["cum"] = np.cumsum(pert["arrivals"], axis=1)
        ra = MOD.run_module_a(tri_a, w_log, cfg)
        sl = slice(S + 14, S + 42)
        truth_sl = ra["targets"]["S_true"][sl]
        for arm_name, arm in ra["arms"].items():
            p, hi, lo = arm.point[sl], arm.hi[sl], arm.lo[sl]
            ok = np.isfinite(truth_sl) & np.isfinite(p) & np.isfinite(hi)
            agg_a[arm_name]["err_sq"].extend(((p[ok] - truth_sl[ok]) ** 2).tolist())
            agg_a[arm_name]["cov"].extend(((truth_sl[ok] >= lo[ok]) & (truth_sl[ok] <= hi[ok])).tolist())
            d95 = truth_sl[ok] - hi[ok]
            agg_a[arm_name]["pb95"].extend(np.maximum(0.95 * d95, -0.05 * d95).tolist())
            agg_a[arm_name]["abs_log"].extend(np.abs(np.log((p[ok] + 1.0) / (truth_sl[ok] + 1.0))).tolist())
    out["ascertainment_drop"] = {
        a: {
            "rmse": float(np.sqrt(np.mean(v["err_sq"]))),
            "coverage_90": float(np.mean(v["cov"])),
            "pinball_95": float(np.mean(v["pb95"])),
            "log_ratio_err": float(np.mean(v["abs_log"])),
            "n_obs": int(len(v["cov"])),
        }
        for a, v in agg_a.items()
    }
    return out


def run_module_b_suite() -> dict:
    mp = DL.build_multipathogen_panel()
    res = {}
    target_fa = 3.0  # matched ~3.0 false alarms per 100 inter-epidemic weeks
    for p in DL.PATHOGENS:
        tr = mp["tracks"][p]
        ww = tr["ww"]
        cl = tr["cl"]
        valid = np.isfinite(ww) & np.isfinite(cl)
        idx = np.where(valid)[0]
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
        ww_s = np.log10(np.maximum(ww[i0:i1], 1.0))
        cl_s = np.log10(np.maximum(cl[i0:i1], 1.0))
        weeks_s = tr["weeks"][i0:i1]

        # Cross-correlation at lags L in -3..+4 (L>0 means WW leads CL by L weeks)
        xcorr = {}
        for L in range(-3, 5):
            if L >= 0:
                x, y = ww_s[: len(ww_s) - L], cl_s[L:]
            else:
                x, y = ww_s[-L:], cl_s[: len(cl_s) + L]
            m = np.isfinite(x) & np.isfinite(y)
            xcorr[f"lag_{L:+d}w"] = float(np.corrcoef(x[m], y[m])[0, 1]) if int(m.sum()) >= 10 else None

        waves = MOD.label_waves(cl_s, smooth=2, rise_thresh=0.45, min_len=4, lookahead=20)
        ie = MOD.interepidemic_mask(len(ww_s), waves, guard=1)

        z_cl = MOD.causal_standardized_increment(cl_s, smooth=2, scale_win=26)
        z_ww = MOD.causal_standardized_increment(ww_s, smooth=2, scale_win=26)
        z_ms = MOD.self_standardize(MOD.fused_increment(z_cl, z_ww), scale_win=26)

        cal_cl = MOD.calibrate_threshold(z_cl, waves, len(ww_s), max_lead=4, ie_mask=ie, target_fa_per_100=target_fa)
        cal_ww = MOD.calibrate_threshold(z_ww, waves, len(ww_s), max_lead=4, ie_mask=ie, target_fa_per_100=target_fa)
        cal_ms = MOD.calibrate_threshold(z_ms, waves, len(ww_s), max_lead=4, ie_mask=ie, target_fa_per_100=target_fa)

        def _pack(c: dict) -> dict:
            pk_leads = [float(w.peak - m["alarm"]) for w, m in zip(waves, c["matched"]) if m["alarm"] is not None]
            return {
                "h": c["h"],
                "n_waves": c["n_waves"],
                "n_detected": c["n_detected"],
                "fa_per_100": c["achieved_fa_per_100"],
                "median_peak_lead_weeks": float(np.median(pk_leads)) if pk_leads else None,
                "mean_peak_lead_weeks": float(np.mean(pk_leads)) if pk_leads else None,
                "peak_leads_weeks": pk_leads,
            }

        res[p] = {
            "n_weeks": int(i1 - i0),
            "date_span": f"{weeks_s[0]}..{weeks_s[-1]}",
            "clinical_channel": str(tr["cl_name"][0]),
            "n_waves": len(waves),
            "xcorr_ww_leads_cl": xcorr,
            "CL-CUSUM": _pack(cal_cl),
            "WW-CUSUM": _pack(cal_ww),
            "MS-CUSUM": _pack(cal_ms),
        }
    return res


def make_figures(mod_a: dict, mod_b: dict) -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    # Fig 1: Freeze & Ascertainment Resilience (Module A)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=180)
    scens = [
        ("Normal\n(2022-24)", mod_a["normal_2022_2024"]),
        ("Holidays\n(Dec-Jan)", mod_a["real_holidays"]),
        ("Freeze\n(5d r=0)", mod_a["freezes"]["L_5"]["arms"]),
        ("Freeze\n(7d r=0)", mod_a["freezes"]["L_7"]["arms"]),
        ("Freeze\n(14d r=0)", mod_a["freezes"]["L_14"]["arms"]),
        ("-50%\nAscert.", mod_a["ascertainment_drop"]),
    ]
    x = np.arange(len(scens))
    wb = 0.25
    colors = {"CL-7d": "#c0392b", "WW-CL": "#e67e22", "MS-ET-ACI": "#117864"}
    for idx_m, (mkey, ylabel, title) in enumerate([
        ("rmse", "RMSE (weekly hospitalisations)", "A. Point Accuracy Under Reporting Shocks"),
        ("log_ratio_err", "Mean |log(pred/true)|", "B. Log-Scale Trajectory Fidelity"),
        ("coverage_90", "90% Interval Coverage (%)", "C. Uncertainty Coverage Resilience"),
    ]):
        ax = axes[idx_m]
        for j, arm in enumerate(("CL-7d", "WW-CL", "MS-ET-ACI")):
            vals = [100 * d[arm][mkey] if mkey == "coverage_90" else d[arm][mkey] for _, d in scens]
            ax.bar(x + (j - 1) * wb, vals, width=wb, color=colors[arm], label=arm)
        if mkey == "coverage_90":
            ax.axhline(90.0, color="#566573", ls=":", lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in scens], fontsize=7.8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.6)
    fig.suptitle("Module A: Real German AMELAG Wastewater + RKI COVID-19 Clinical Fusion", fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(RES_DIR, "fig_ww_freeze_resilience.png"))
    plt.close(fig)

    # Fig 2: Multi-Pathogen Quickest Resurgence Detection (Module B)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=180)
    paths = list(DL.PATHOGENS)
    xp = np.arange(len(paths))
    wb = 0.25
    for k, col in [("CL-CUSUM", "#c0392b"), ("WW-CUSUM", "#2980b9"), ("MS-CUSUM", "#117864")]:
        off = {"CL-CUSUM": -wb, "WW-CUSUM": 0.0, "MS-CUSUM": wb}[k]
        med_l = [mod_b[p][k]["median_peak_lead_weeks"] or 0.0 for p in paths]
        det_r = [100.0 * mod_b[p][k]["n_detected"] / max(mod_b[p]["n_waves"], 1) for p in paths]
        axes[0].bar(xp + off, med_l, width=wb, color=col, label=k)
        axes[1].bar(xp + off, det_r, width=wb, color=col, label=k)
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xticks(xp); axes[0].set_xticklabels(paths, fontsize=8.8)
    axes[0].set_ylabel("Median weeks before clinical peak")
    axes[0].set_title("A. Early-Warning Lead Before Peak (3 Pathogens)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8.0)

    axes[1].set_xticks(xp); axes[1].set_xticklabels(paths, fontsize=8.8)
    axes[1].set_ylabel("Waves detected (%)")
    axes[1].set_ylim(0, 112)
    axes[1].set_title("B. Wave Detection Rate at Matched False-Alarm Rate", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=8.0)
    fig.suptitle("Module B: Multi-Pathogen Quickest Resurgence Detection (SARS-CoV-2, Influenza, RSV)", fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(RES_DIR, "fig_multipathogen_leadtime.png"))
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RES_DIR, exist_ok=True)
    man = write_manifest()
    print("[1/2] Running Module A (COVID Freeze-Resilient Fusion)...", flush=True)
    mod_a = run_module_a_suite()
    print("[2/2] Running Module B (SARS-CoV-2, Influenza, RSV CUSUM)...", flush=True)
    mod_b = run_module_b_suite()
    make_figures(mod_a, mod_b)

    res = {"manifest": man, "module_a": mod_a, "module_b": mod_b, "seconds": time.perf_counter() - t0}
    with open(os.path.join(RES_DIR, "multisource_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("\n=== TRACK 3 KEY RESULTS ===")
    for lbl, blk in [
        ("Normal 2022-24", mod_a["normal_2022_2024"]),
        ("Real Holidays", mod_a["real_holidays"]),
        ("Freeze 5d (r=0)", mod_a["freezes"]["L_5"]["arms"]),
        ("Freeze 7d (r=0)", mod_a["freezes"]["L_7"]["arms"]),
        ("Freeze 14d (r=0)", mod_a["freezes"]["L_14"]["arms"]),
        ("-50% Ascertainment", mod_a["ascertainment_drop"]),
    ]:
        print(f"[{lbl}]")
        for arm in ("CL-7d", "WW-CL", "MS-ET-ACI"):
            d = blk[arm]
            print(f"  {arm:10s}: cov={100*d['coverage_90']:5.1f}% rmse={d['rmse']:7.1f} log_err={d['log_ratio_err']:.3f} pb={d.get('pinball_95', d.get('pinball_avg', 0)):.2f}")
    print("\n[Module B Multi-Pathogen Peak Lead Times (weeks before clinical peak)]")
    for p, d in mod_b.items():
        print(f"  {p:15s} ({d['date_span']}, {d['n_waves']} waves), xcorr(0/+1/+2w)={d['xcorr_ww_leads_cl']['lag_+0w']:.3f}/{d['xcorr_ww_leads_cl']['lag_+1w']:.3f}/{d['xcorr_ww_leads_cl']['lag_+2w']:.3f}:")
        for c in ("CL-CUSUM", "WW-CUSUM", "MS-CUSUM"):
            x = d[c]
            print(f"    {c:9s}: det={x['n_detected']}/{x['n_waves']} med_peak_lead={x['median_peak_lead_weeks']}w mean={x['mean_peak_lead_weeks']}w FA={x['fa_per_100']:.2f}/100w")


if __name__ == "__main__":
    main()
