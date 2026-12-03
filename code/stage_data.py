#!/usr/bin/env python3
"""
Stage compact, self-contained, SHA-256-verified multi-country surveillance archives for
`multisource-ww-surveillance`:
  1. `data/de_multisource_triangles.npz`:
       - National DE COVID-19 reporting triangle (`D=21`, clean & raw, 1,334d, 80+d truth)
       - All 16 German Bundesländer reporting triangles (`states_00plus`, `states_raw_00plus`,
         `states_final_80plus`, sorted `DE-BB`..`DE-TH`)
       - Exact population-weighted geometric-mean AMELAG wastewater raw `viruslast` aligned
         causally forward to week-ending Wednesday on every Bundesland (`states_ww_dates`,
         `states_ww_viruslast` (16, T_de_ww)) plus causal +7d as-of daily log10 curves.
       - STRICT CAUSALITY: centered GAM smoother columns (`vorhersage`, bounds) are NEVER read
         or stored anywhere in staged archives!
  2. `data/us_cdc_multisource.npz`:
       - Official US CDC NHSN weekly hospital admissions (`mpgq-jmmr`, `USA` national + 17 states
         from 2022-01-01 onward: `totalconfc19newadm`, `totalconfflunewadm`, `totalconfrsvnewadm`)
       - Official US CDC NWSS raw wastewater concentration (`j9g8-acpt`, server-aggregated weekly/daily
         by `state_territory` & `sample_collect_date`, strictly causal raw `pcr_target_avg_conc_lin`,
         zero centered smoothers).
  3. `data/data_manifest.json`: SHA-256 checksums for all staged inputs and archives.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(CODE_DIR)
ROOT_DIR = os.path.dirname(PROJ_DIR)
DATA_DIR = os.path.join(PROJ_DIR, "data")
DEFAULT_RKI_DIR = os.path.join(ROOT_DIR, "et-aci-nowcasting", "data")

AMELAG_SITES_URL = "https://raw.githubusercontent.com/robert-koch-institut/Abwassersurveillance_AMELAG/main/amelag_einzelstandorte.tsv"
US_NHSN_BASE = "https://data.cdc.gov/resource/mpgq-jmmr.csv"
US_NWSS_BASE = "https://data.cdc.gov/resource/j9g8-acpt.csv"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    """Cross-platform HTTP fetch with retries (no Windows-only shell dependency)."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "multisource-ww-surveillance/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if data:
                return data
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    curl_bin = shutil.which("curl") or shutil.which("curl.exe")
    if curl_bin:
        res = subprocess.run([curl_bin, "-sL", "--retry", "2", url], capture_output=True, timeout=timeout)
        if res.returncode == 0 and res.stdout:
            return res.stdout
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _fetch_text(url: str, timeout: int = 60) -> str:
    return _fetch_bytes(url, timeout=timeout).decode("utf-8")


def _load_rki_triangle_arrays(rki_dir: str) -> dict:
    clean_p = os.path.join(rki_dir, "rki_clean_triangles.npz")
    raw_p = os.path.join(rki_dir, "rki_raw_triangles.npz")
    existing_de = os.path.join(DATA_DIR, "de_multisource_triangles.npz")
    if os.path.isfile(clean_p) and os.path.isfile(raw_p):
        rc = np.load(clean_p, allow_pickle=False)
        rr = np.load(raw_p, allow_pickle=False)
        return {
            "dates": rc["dates"].astype("U10"),
            "dow": rc["dow"].astype(np.int64),
            "de_00plus": rc["de_00plus"].astype(np.float64),
            "de_raw_00plus": rr["de_00plus"].astype(np.float64),
            "de_final_80plus": rc["de_final_80plus"].astype(np.float64),
            "states_00plus": rc["states_00plus"].astype(np.float64),
            "states_raw_00plus": rr["states_00plus"].astype(np.float64),
            "states_final_80plus": rc["states_final_80plus"].astype(np.float64),
            "state_names": rc["state_names"].astype("U10"),
        }
    if os.path.isfile(existing_de):
        ex = np.load(existing_de, allow_pickle=False)
        return {k: ex[k] for k in (
            "dates", "dow", "de_00plus", "de_raw_00plus", "de_final_80plus",
            "states_00plus", "states_raw_00plus", "states_final_80plus", "state_names",
        )}
    raise FileNotFoundError(
        f"Neither RKI triangle archives in '{rki_dir}' nor bundled '{existing_de}' exist. "
        "Provide --rki-dir pointing to `rki_clean_triangles.npz` & `rki_raw_triangles.npz`."
    )


def stage_germany_archive(rki_dir: str = DEFAULT_RKI_DIR) -> dict:
    tri = _load_rki_triangle_arrays(rki_dir)
    state_names = tri["state_names"].astype(str).tolist()  # ['DE-BB', ..., 'DE-TH']
    de_codes = [s.replace("DE-", "") for s in state_names]

    tmp_sites = os.path.join(DATA_DIR, "_tmp_amelag_sites.tsv")
    print("[DE] Downloading amelag_einzelstandorte.tsv (~59 MB) to aggregate 16 Bundesländer...", flush=True)
    try:
        with open(tmp_sites, "wb") as f:
            f.write(_fetch_bytes(AMELAG_SITES_URL, timeout=120))
        # Read ONLY causal raw measurement columns — explicitly EXCLUDE centered smoother 'vorhersage' & bounds!
        df = pd.read_csv(
            tmp_sites, sep="\t",
            usecols=["standort", "bundesland", "datum", "viruslast", "einwohner", "typ"],
            dtype={"standort": str, "bundesland": str, "datum": str, "typ": str},
        )
    finally:
        if os.path.exists(tmp_sites):
            os.remove(tmp_sites)

    df = df[df["typ"] == "SARS-CoV-2"].copy()
    df["viruslast"] = pd.to_numeric(df["viruslast"], errors="coerce")
    df["einwohner"] = pd.to_numeric(df["einwohner"], errors="coerce").fillna(1.0)
    df = df[df["viruslast"].notna() & (df["viruslast"] > 0) & df["bundesland"].isin(de_codes)].copy()
    df["log10_vl"] = np.log10(np.maximum(df["viruslast"].to_numpy(dtype=np.float64), 1.0))
    df["w"] = np.maximum(df["einwohner"].to_numpy(dtype=np.float64), 1.0)
    df["w_log"] = df["w"] * df["log10_vl"]

    # Map every site sample date FORWARD to the canonical week-ending Wednesday (Thu..Wed week ending,
    # strictly preventing Thu-Sun samples from shifting backward ahead of sampling date!)
    dt_parsed = pd.to_datetime(df["datum"])
    days_to_wed = (2 - dt_parsed.dt.dayofweek) % 7
    df["wk_wed"] = (dt_parsed + pd.to_timedelta(days_to_wed, unit="D")).dt.strftime("%Y-%m-%d")

    grp = df.groupby(["bundesland", "wk_wed"], as_index=False)[["w_log", "w"]].sum()
    grp["log10_geom_mean"] = grp["w_log"] / grp["w"]
    grp["vl_geom_mean"] = np.power(10.0, grp["log10_geom_mean"])

    all_ww_dates = np.asarray(sorted(grp["wk_wed"].unique().tolist()), dtype="U10")
    date_to_idx = {str(d): i for i, d in enumerate(all_ww_dates)}
    states_ww_vl = np.full((len(state_names), len(all_ww_dates)), np.nan, dtype=np.float64)
    for _, row in grp.iterrows():
        si = de_codes.index(str(row["bundesland"]))
        di = date_to_idx[str(row["wk_wed"])]
        states_ww_vl[si, di] = float(row["vl_geom_mean"])

    # Causal daily as-of log10 matrix for the 16 states on RKI dates (+7d publication lag from week-ending Wed)
    rki_dates = tri["dates"].astype("U10")
    clin_dt = np.asarray([str(x) for x in rki_dates], dtype="datetime64[D]")
    ww_dt = np.asarray([str(x) for x in all_ww_dates], dtype="datetime64[D]") + np.timedelta64(7, "D")
    states_ww_asof = np.full((len(state_names), len(rki_dates)), np.nan, dtype=np.float64)
    for si in range(len(state_names)):
        valid = np.isfinite(states_ww_vl[si])
        if valid.sum() < 5:
            continue
        av_s = ww_dt[valid]
        vl_s = states_ww_vl[si, valid]
        idx = np.searchsorted(av_s, clin_dt, side="right") - 1
        ok = idx >= 0
        states_ww_asof[si, ok] = np.log10(np.maximum(vl_s[idx[ok]], 1.0))

    out_path = os.path.join(DATA_DIR, "de_multisource_triangles.npz")
    np.savez_compressed(
        out_path,
        dates=rki_dates,
        dow=tri["dow"].astype(np.int64),
        de_00plus=tri["de_00plus"].astype(np.float64),
        de_raw_00plus=tri["de_raw_00plus"].astype(np.float64),
        de_final_80plus=tri["de_final_80plus"].astype(np.float64),
        states_00plus=tri["states_00plus"].astype(np.float64),
        states_raw_00plus=tri["states_raw_00plus"].astype(np.float64),
        states_final_80plus=tri["states_final_80plus"].astype(np.float64),
        state_names=np.asarray(state_names, dtype="U10"),
        states_ww_dates=all_ww_dates,
        states_ww_vl=states_ww_vl,
        states_ww_log_asof=states_ww_asof,
    )
    print(f"[DE] Saved {out_path}: 16 states x {len(all_ww_dates)} WW weeks ({all_ww_dates[0]}..{all_ww_dates[-1]})")
    return {"file": "data/de_multisource_triangles.npz", "sha256": sha256_file(out_path), "n_ww_weeks": int(len(all_ww_dates)), "span": f"{all_ww_dates[0]}..{all_ww_dates[-1]}"}


def stage_us_archive() -> dict:
    print("[US] Querying official US CDC NHSN hospital admissions (mpgq-jmmr)...", flush=True)
    u_nhsn = US_NHSN_BASE + "?" + urllib.parse.urlencode({
        "$select": "weekendingdate,jurisdiction,totalconfc19newadm,totalconfflunewadm,totalconfrsvnewadm,totalconfc19hosppats",
        "$where": "weekendingdate >= '2022-01-01'",
        "$limit": 50000,
    })
    df_h = pd.read_csv(io.StringIO(_fetch_text(u_nhsn)))
    df_h["wk_end"] = df_h["weekendingdate"].astype(str).str[:10]
    df_h["jur"] = df_h["jurisdiction"].astype(str).str.upper().str.strip()
    for col in ("totalconfc19newadm", "totalconfflunewadm", "totalconfrsvnewadm", "totalconfc19hosppats"):
        df_h[col] = pd.to_numeric(df_h[col], errors="coerce")

    print("[US] Querying official US CDC NWSS SARS-CoV-2 site concentrations (j9g8-acpt)...", flush=True)
    chunks = []
    for st_grp_offset in range(0, 200000, 50000):
        u_nw = US_NWSS_BASE + "?" + urllib.parse.urlencode({
            "$select": "state_territory,sample_collect_date,avg(pcr_target_avg_conc_lin) as conc_mean,avg(pcr_target_flowpop_lin) as flowpop_mean,sum(population_served) as pop_sum,count(record_id) as n_samp",
            "$where": "pcr_target='sars-cov-2' AND sample_collect_date >= '2022-01-01' AND pcr_target_avg_conc_lin > 0",
            "$group": "state_territory,sample_collect_date",
            "$order": "sample_collect_date,state_territory",
            "$limit": 50000,
            "$offset": st_grp_offset,
        })
        part = pd.read_csv(io.StringIO(_fetch_text(u_nw, timeout=90)))
        if len(part) == 0:
            break
        chunks.append(part)
        if len(part) < 50000:
            break
    df_w = pd.concat(chunks, ignore_index=True)
    df_w["jur"] = df_w["state_territory"].astype(str).str.upper().str.strip()
    df_w["dt"] = pd.to_datetime(df_w["sample_collect_date"].astype(str).str[:10])
    df_w["conc_mean"] = pd.to_numeric(df_w["conc_mean"], errors="coerce")
    df_w["pop_sum"] = pd.to_numeric(df_w["pop_sum"], errors="coerce").fillna(1.0)
    df_w = df_w[df_w["conc_mean"].notna() & (df_w["conc_mean"] > 0)].copy()

    # Align NWSS samples forward to CDC NHSN week-ending Saturday: wk_end = dt + (5 - dt.dayofweek) % 7 days
    days_to_sat = (5 - df_w["dt"].dt.dayofweek) % 7
    df_w["wk_end"] = (df_w["dt"] + pd.to_timedelta(days_to_sat, unit="D")).dt.strftime("%Y-%m-%d")
    df_w["log10_conc"] = np.log10(np.maximum(df_w["conc_mean"].to_numpy(dtype=np.float64), 1.0))
    df_w["w"] = np.maximum(df_w["pop_sum"].to_numpy(dtype=np.float64), 1.0)
    df_w["w_log"] = df_w["w"] * df_w["log10_conc"]

    gw_st = df_w.groupby(["jur", "wk_end"], as_index=False)[["w_log", "w"]].sum()
    gw_st["ww_log10"] = gw_st["w_log"] / gw_st["w"]

    gw_us = df_w.groupby("wk_end", as_index=False)[["w_log", "w"]].sum()
    gw_us["jur"] = "USA"
    gw_us["ww_log10"] = gw_us["w_log"] / gw_us["w"]
    gw_all = pd.concat([gw_us[["jur", "wk_end", "ww_log10"]], gw_st[["jur", "wk_end", "ww_log10"]]], ignore_index=True)

    cand_jurs = ["USA", "CA", "TX", "NY", "FL", "PA", "IL", "OH", "GA", "NC", "MI", "VA", "WA", "MA", "CO", "MN", "WI", "AZ"]
    common_wks_usa = sorted(
        set(df_h[(df_h["jur"] == "USA") & df_h["totalconfc19newadm"].notna()]["wk_end"])
        & set(gw_all[gw_all["jur"] == "USA"]["wk_end"])
    )
    wk_arr = np.asarray(common_wks_usa, dtype="U10")
    kept_jurs = ["USA"]
    for j in cand_jurs[1:]:
        sub_h = df_h[(df_h["jur"] == j) & df_h["wk_end"].isin(common_wks_usa) & df_h["totalconfc19newadm"].notna()]
        sub_w = gw_all[(gw_all["jur"] == j) & gw_all["wk_end"].isin(common_wks_usa)]
        if len(set(sub_h["wk_end"]) & set(sub_w["wk_end"])) >= int(0.85 * len(common_wks_usa)):
            kept_jurs.append(j)

    J, W = len(kept_jurs), len(wk_arr)
    wk_idx = {str(w): i for i, w in enumerate(wk_arr)}
    jur_idx = {j: i for i, j in enumerate(kept_jurs)}

    c19_adm = np.full((J, W), np.nan, dtype=np.float64)
    flu_adm = np.full((J, W), np.nan, dtype=np.float64)
    rsv_adm = np.full((J, W), np.nan, dtype=np.float64)
    ww_log10 = np.full((J, W), np.nan, dtype=np.float64)

    for _, r in df_h[df_h["jur"].isin(kept_jurs) & df_h["wk_end"].isin(wk_idx)].iterrows():
        ji, wi = jur_idx[str(r["jur"])], wk_idx[str(r["wk_end"])]
        c19_adm[ji, wi] = r["totalconfc19newadm"]
        flu_adm[ji, wi] = r["totalconfflunewadm"]
        rsv_adm[ji, wi] = r["totalconfrsvnewadm"]

    for _, r in gw_all[gw_all["jur"].isin(kept_jurs) & gw_all["wk_end"].isin(wk_idx)].iterrows():
        ji, wi = jur_idx[str(r["jur"])], wk_idx[str(r["wk_end"])]
        ww_log10[ji, wi] = r["ww_log10"]

    out_path = os.path.join(DATA_DIR, "us_cdc_multisource.npz")
    np.savez_compressed(
        out_path,
        weeks=wk_arr,
        jurisdictions=np.asarray(kept_jurs, dtype="U8"),
        c19_adm=c19_adm,
        flu_adm=flu_adm,
        rsv_adm=rsv_adm,
        ww_log10=ww_log10,
    )
    print(f"[US] Saved {out_path}: {J} jurisdictions ({kept_jurs}) x {W} weeks ({wk_arr[0]}..{wk_arr[-1]})")
    return {"file": "data/us_cdc_multisource.npz", "sha256": sha256_file(out_path), "jurisdictions": kept_jurs, "n_weeks": int(W), "span": f"{wk_arr[0]}..{wk_arr[-1]}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage multi-country surveillance archives and SHA-256 manifest.")
    parser.add_argument("--rki-dir", default=DEFAULT_RKI_DIR, help="Optional directory containing rki_clean_triangles.npz & rki_raw_triangles.npz.")
    parser.add_argument("--de-only", action="store_true", help="Refresh only de_multisource_triangles.npz while preserving existing us_cdc_multisource info if present.")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    man_path = os.path.join(DATA_DIR, "data_manifest.json")
    prev = {}
    if os.path.isfile(man_path):
        with open(man_path, "r", encoding="utf-8") as f:
            prev = json.load(f).get("datasets", {})

    de_info = stage_germany_archive(rki_dir=args.rki_dir)
    if args.de_only and "us_cdc_multisource" in prev and os.path.isfile(os.path.join(DATA_DIR, "us_cdc_multisource.npz")):
        us_info = prev["us_cdc_multisource"]
    else:
        us_info = stage_us_archive()

    raw_files = [
        "amelag_aggregierte_kurve.tsv",
        "Aktuell_Deutschland_COVID-19-Hospitalisierungen.csv",
        "IfSG_Influenzafaelle.tsv",
        "ARE-Konsultationsinzidenz.tsv",
    ]
    man = {"datasets": {
        "de_multisource_triangles": de_info,
        "us_cdc_multisource": us_info,
    }}
    for fn in raw_files:
        p = os.path.join(DATA_DIR, fn)
        if os.path.exists(p):
            man["datasets"][fn] = {"file": f"data/{fn}", "sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    print("Manifest written successfully.")


if __name__ == "__main__":
    main()
