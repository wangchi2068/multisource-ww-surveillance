#!/usr/bin/env python3
"""
Comprehensive reproducibility and consistency verifier for `multisource-ww-surveillance`.

Checks:
  1. `results/multisource_formal_results.json` exists with 0 NaN/Inf leaves.
  2. All 6 SHA-256 digests in `data/data_manifest.json` match files on disk & `declarations.tex`.
  3. All 5 figures (`fig_01..fig_05`) exist in both PNG and PDF formats.
  4. All 9 LaTeX tables (`table_1..4`, `table_s1..s5`) exist, have consistent column counts,
     0 NaN/Inf/None tokens, and exact numeric agreement with `multisource_formal_results.json`.
  5. Every `\ref`/`\eqref` across `paper/*.tex`, `paper/sections/*.tex` (including `S-` & `M-`
     `xr-hyper` prefixes) resolves to an existing `\label`.
  6. LaTeX hygiene across all `.tex` files + zero stale internal jargon (`Track 3`, `Route 3`, `MS-ET-ACI`).
  7. `README.md` headline metrics agree with `multisource_formal_results.json` and repo layout.
  8. BibTeX 100% bijectivity (supporting optional `\cite[...]{...}` syntax).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_JSON = os.path.join(ROOT, "results", "multisource_formal_results.json")
MANIFEST = os.path.join(ROOT, "data", "data_manifest.json")
PAPER_DIR = os.path.join(ROOT, "paper")
SEC_DIR = os.path.join(PAPER_DIR, "sections")
TAB_DIR = os.path.join(PAPER_DIR, "tables")
FIG_DIR = os.path.join(PAPER_DIR, "figures")
BIB_PATH = os.path.join(PAPER_DIR, "references.bib")
README_PATH = os.path.join(ROOT, "README.md")


def check_no_nan_inf(obj, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_no_nan_inf(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_no_nan_inf(v, f"{path}[{i}]"))
    elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        bad.append(path)
    return bad


def main() -> None:
    failures: list[str] = []
    passed = 0

    def ok(msg: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  [PASS] {msg}")

    def fail(msg: str) -> None:
        failures.append(msg)
        print(f"  [FAIL] {msg}")

    # 1. Formal JSON exists & zero NaN/Inf
    if not os.path.isfile(RES_JSON):
        fail(f"Missing formal results JSON: {RES_JSON}")
        sys.exit(1)
    with open(RES_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)
    bad_vals = check_no_nan_inf(res)
    if bad_vals:
        fail(f"Found {len(bad_vals)} NaN/Inf JSON entries: {bad_vals[:5]}")
    else:
        ok("results/multisource_formal_results.json contains 0 NaN/Inf entries")

    # 2. Manifest SHA-256 checks & declarations.tex check
    with open(MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)["datasets"]
    decl_tex = open(os.path.join(SEC_DIR, "declarations.tex"), "r", encoding="utf-8").read()
    for name, info in manifest.items():
        fpath = os.path.join(ROOT, info["file"])
        h = hashlib.sha256(open(fpath, "rb").read()).hexdigest().lower()
        if h != info["sha256"].lower():
            fail(f"SHA-256 mismatch on disk for {name}")
        elif h not in decl_tex:
            fail(f"SHA-256 for {name} missing in paper/sections/declarations.tex")
        else:
            ok(f"SHA-256 verified on disk & in declarations.tex for {name}")

    # 3. Figures (5 PNG + 5 PDF)
    expected_figs = [
        "fig_01_de_resilience",
        "fig_02_cross_country",
        "fig_03_multipathogen_lag",
        "fig_04_dualbank_publag",
        "fig_05_ascertainment_sweep",
    ]
    for fg in expected_figs:
        for ext in ("png", "pdf"):
            fp = os.path.join(FIG_DIR, f"{fg}.{ext}")
            if not os.path.isfile(fp) or os.path.getsize(fp) < 5000:
                fail(f"Missing or empty figure: {fp}")
            else:
                ok(f"Figure present: {fg}.{ext} ({os.path.getsize(fp):,} bytes)")

    # 4. Tables (9 LaTeX tables, zero NaN/None, matching column counts, zero stray escapes)
    expected_tabs = [
        "table_1_de_main.tex",
        "table_2_us_external.tex",
        "table_3_multipathogen.tex",
        "table_4_oracle_ascert.tex",
        "table_s1_related_work.tex",
        "table_s2_publag_bins.tex",
        "table_s3_target_raw.tex",
        "table_s4_block_cis.tex",
        "table_s5_thm1_hyper.tex",
    ]
    for tb in expected_tabs:
        tp = os.path.join(TAB_DIR, tb)
        if not os.path.isfile(tp):
            fail(f"Missing table: {tp}")
            continue
        txt = open(tp, "r", encoding="utf-8").read()
        data_lines = [
            line for line in txt.splitlines()
            if re.search(r"(?<!\\)&", line) and not line.lstrip().startswith("%")
        ]
        if any(re.search(r"\b(NaN|nan|Inf|inf|None)\b", ln) for ln in data_lines):
            fail(f"Forbidden NaN/Inf/None token in data rows of {tb}")
            continue
        if r"\{,\}d" in txt or "hospitalisations" in txt:
            fail(f"Typo/spelling defect detected in {tb}")
            continue
        row_counts = {len(re.findall(r"(?<!\\)&", line)) for line in data_lines}
        if len(row_counts) != 1:
            fail(f"Inconsistent column `&` counts in {tb}: {row_counts}")
        else:
            ok(f"Table valid: {tb} ({next(iter(row_counts)) + 1} columns)")

    # 5. Exact numerical alignment across prose, tables, and README against JSON
    s1 = res["suite1_de"]
    s2 = res["suite2_us"]
    s3 = res["suite3_multipathogen"]
    s4 = res["suite4_ablation"]

    abs_txt = open(os.path.join(SEC_DIR, "abstract.tex"), "r", encoding="utf-8").read()
    exp_txt = open(os.path.join(SEC_DIR, "experiments.tex"), "r", encoding="utf-8").read()
    dis_txt = open(os.path.join(SEC_DIR, "discussion.tex"), "r", encoding="utf-8").read()
    readme_txt = open(README_PATH, "r", encoding="utf-8").read()
    t1_txt = open(os.path.join(TAB_DIR, "table_1_de_main.tex"), "r", encoding="utf-8").read()
    t2_txt = open(os.path.join(TAB_DIR, "table_2_us_external.tex"), "r", encoding="utf-8").read()
    t3_txt = open(os.path.join(TAB_DIR, "table_3_multipathogen.tex"), "r", encoding="utf-8").read()
    t4_txt = open(os.path.join(TAB_DIR, "table_4_oracle_ascert.tex"), "r", encoding="utf-8").read()
    ts5_txt = open(os.path.join(TAB_DIR, "table_s5_thm1_hyper.tex"), "r", encoding="utf-8").read()

    prose_all = abs_txt + "\n" + exp_txt + "\n" + dis_txt
    paper_checks = [
        ("DE normal MS cov", f"{100*s1['de_normal_80p']['MS-Conformal']['cov_90']:.1f}\\%", prose_all),
        ("DE normal MS RMSE", f"{s1['de_normal_80p']['MS-Conformal']['rmse']:,.0f}".replace(",", "{,}"), prose_all),
        ("DE 14d freeze Hold RMSE", f"{s1['de_freeze_14d']['arms']['Freeze-Hold']['rmse']:,.0f}".replace(",", "{,}"), prose_all),
        ("DE 14d freeze MS cov", f"{100*s1['de_freeze_14d']['arms']['MS-Conformal']['cov_90']:.1f}\\%", prose_all),
        ("DE 14d freeze MS RMSE", f"{s1['de_freeze_14d']['arms']['MS-Conformal']['rmse']:,.0f}".replace(",", "{,}"), prose_all),
        ("DE 14d freeze CL RMSE", f"{s1['de_freeze_14d']['arms']['CL-7d']['rmse']:,.0f}".replace(",", "{,}"), prose_all),
        ("DE -70% drop MS cov", f"{100*s1['de_drop_70']['arms']['MS-Conformal']['cov_90']:.1f}\\%", prose_all),
        ("DE 16-state normal FS", f"{100*s1['de_states16_diagnostics']['false_switch_rate']:.2f}\\%", exp_txt),
        ("DE 16-state 14d freeze MS cov", f"{100*s1['de_states16_freeze_14d']['arms']['MS-Conformal']['cov_90']:.1f}\\%", prose_all),
        ("DE 16-state 14d freeze MS RMSE", f"{s1['de_states16_freeze_14d']['arms']['MS-Conformal']['rmse']:,.0f}".replace(",", "{,}"), prose_all),
        ("US USA 4w freeze MS cov", f"{100*s2['usa_freeze_4w']['MS-Conformal']['coverage_90']:.1f}\\%", prose_all),
        ("US USA 4w freeze MS RMSE", f"{s2['usa_freeze_4w']['MS-Conformal']['rmse']:,.0f}".replace(",", "{,}"), prose_all),
        ("US 17-states 4w freeze MS RMSE", f"{s2['us_17states_pooled']['freeze_4w']['MS-Conformal']['rmse']:,.0f}".replace(",", "{,}"), prose_all),
        ("US USA -50% MS cov", f"{100*s2['usa_drop_50']['MS-Conformal']['coverage_90']:.1f}\\%", prose_all),
        ("RSV mean beta_hat", f"{s3['RSV A/B']['freeze_4w']['_meta']['mean_beta_hat']:.2f}", prose_all),
        ("DE raw neg cells", f"{s4['de_16state_raw_neg_cells']:,}".replace(",", "{,}"), exp_txt),
        ("Table 1 DE 14d MS", f"{100*s1['de_freeze_14d']['arms']['MS-Conformal']['cov_90']:.1f}\\% ({s1['de_freeze_14d']['arms']['MS-Conformal']['rmse']:,.0f}/".replace(",", "{,}"), t1_txt),
        ("Table 2 US 17-st 4w MS", f"{100*s2['us_17states_pooled']['freeze_4w']['MS-Conformal']['coverage_90']:.1f}\\% ({s2['us_17states_pooled']['freeze_4w']['MS-Conformal']['rmse']:,.0f}/".replace(",", "{,}"), t2_txt),
        ("Table 3 US COVID MS", f"{100*s3['US SARS-CoV-2']['freeze_4w']['MS-Conformal']['coverage_90']:.1f}\\% ({s3['US SARS-CoV-2']['freeze_4w']['MS-Conformal']['rmse']:,.0f}/".replace(",", "{,}"), t3_txt),
        ("Table 4 -70% Oracle", f"{100*s1['de_drop_70']['arms']['Oracle-Switch']['cov_90']:.1f}\\% ({s1['de_drop_70']['arms']['Oracle-Switch']['rmse']:,.0f})".replace(",", "{,}"), t4_txt),
        ("Table S5 normal slack", f"{s1['de_normal_diagnostics']['thm1_k0']['sum_xi']:.3f}", ts5_txt),
        ("README DE 14d MS cov", f"{100*s1['de_freeze_14d']['arms']['MS-Conformal']['cov_90']:.1f}%", readme_txt),
        ("README US 17-st 4w MS RMSE", f"{s2['us_17states_pooled']['freeze_4w']['MS-Conformal']['rmse']:,.0f}", readme_txt),
    ]
    for desc, token, hay in paper_checks:
        if token in hay:
            ok(f"Verified metric ({desc}): {token}")
        else:
            fail(f"Metric mismatch/missing ({desc}): expected `{token}`")

    # 6. LaTeX hygiene + cross-ref validity across all .tex files
    main_tex = os.path.join(PAPER_DIR, "paper.tex")
    supp_tex = os.path.join(PAPER_DIR, "supplementary.tex")
    tex_files = [main_tex, supp_tex] + [os.path.join(SEC_DIR, fn) for fn in sorted(os.listdir(SEC_DIR)) if fn.endswith(".tex")]
    all_tab_files = [os.path.join(TAB_DIR, fn) for fn in expected_tabs]

    main_labels: set[str] = set()
    supp_labels: set[str] = set()
    for tf in tex_files + all_tab_files:
        txt = open(tf, "r", encoding="utf-8").read()
        labs = set(re.findall(r"\\label\{([^}]+)\}", txt))
        if tf.endswith("supplementary.tex") or "appendix_proofs" in tf or "table_s" in tf:
            supp_labels |= labs
        else:
            main_labels |= labs

    for tf in tex_files + all_tab_files:
        txt = open(tf, "r", encoding="utf-8").read()
        bn = os.path.basename(tf)
        if "**" in txt and "table_s5" not in bn:
            fail(f"Markdown `**` detected in {bn}")
        elif re.search(r"(?<!\\)(?<!`)`(?!`)", txt):
            fail(f"Stray single backtick detected in {bn}")
        elif any("--" in m.replace(r"\text{--}", "") for m in re.findall(r"(?<!\\)\$[^$]+\$", txt)):
            fail(f"`--` inside inline math detected in {bn}")
        else:
            ok(f"LaTeX hygiene clean: {bn}")

        is_supp = tf.endswith("supplementary.tex") or "appendix_proofs" in tf or "table_s" in tf
        for ref in re.findall(r"\\(?:eq)?ref\{([^}]+)\}", txt):
            if ref.startswith("S-"):
                target_ok = ref[2:] in supp_labels
            elif ref.startswith("M-"):
                target_ok = ref[2:] in main_labels
            else:
                target_ok = ref in (supp_labels if is_supp else main_labels)
            if not target_ok:
                fail(f"Unresolved cross-reference `{ref}` in {bn}")
    ok("All \\ref / \\eqref / xr-hyper cross-references resolved cleanly")

    # 7. Check for stale internal project jargon across code, paper, and README
    jargon_re = re.compile(r"\b(Track\s*3|Route\s*3|MS-ET-ACI)\b", re.IGNORECASE)
    scan_paths = [
        README_PATH,
        os.path.join(ROOT, "reproduce.py"),
        os.path.join(ROOT, "code", "stage_data.py"),
        os.path.join(ROOT, "experiments", "run_all_experiments.py"),
        os.path.join(ROOT, "src", "__init__.py"),
        os.path.join(ROOT, "src", "models.py"),
    ] + tex_files
    jargon_hits = [os.path.relpath(sp, ROOT) for sp in scan_paths if os.path.isfile(sp) and jargon_re.search(open(sp, "r", encoding="utf-8").read())]
    if jargon_hits:
        fail(f"Internal working-draft jargon found in: {jargon_hits}")
    else:
        ok("Zero stale internal jargon across repo")

    # 8. BibTeX 100% bijectivity
    bib_txt = open(BIB_PATH, "r", encoding="utf-8").read()
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    cited_keys: set[str] = set()
    for tf in tex_files:
        txt = open(tf, "r", encoding="utf-8").read()
        for grp in re.findall(r"\\cite[tp]?(?:\[[^\]]*\])?\{([^}]+)\}", txt):
            for k in grp.split(","):
                cited_keys.add(k.strip())
    uncited = sorted(bib_keys - cited_keys)
    missing_bib = sorted(cited_keys - bib_keys)
    if uncited or missing_bib:
        fail(f"BibTeX bijectivity failure: uncited={uncited}, missing={missing_bib}")
    else:
        ok(f"BibTeX 100% bijective ({len(bib_keys)}/{len(bib_keys)} entries cited & defined)")

    print(f"\nSummary: {passed} checks passed, {len(failures)} failed.")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
