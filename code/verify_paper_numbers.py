#!/usr/bin/env python3
"""
Verification script checking JSON outputs, SHA-256 data provenance, figures,
LaTeX tables, manuscript numerical consistency, LaTeX hygiene, and BibTeX bijectivity.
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

    # 4. Tables (8 LaTeX tables, zero NaN/None, matching column counts)
    expected_tabs = [
        "table_1_de_main.tex",
        "table_2_us_external.tex",
        "table_3_multipathogen.tex",
        "table_4_oracle_ascert.tex",
        "table_s1_related_work.tex",
        "table_s2_publag_bins.tex",
        "table_s3_target_raw.tex",
        "table_s4_block_cis.tex",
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
        row_counts = {len(re.findall(r"(?<!\\)&", line)) for line in data_lines}
        if len(row_counts) != 1:
            fail(f"Inconsistent column `&` counts in {tb}: {row_counts}")
        else:
            ok(f"Table valid: {tb} ({next(iter(row_counts)) + 1} columns)")

    # 5. Exact headline number checks in abstract.tex and experiments.tex
    abs_txt = open(os.path.join(SEC_DIR, "abstract.tex"), "r", encoding="utf-8").read()
    exp_txt = open(os.path.join(SEC_DIR, "experiments.tex"), "r", encoding="utf-8").read()
    combined_text = abs_txt + "\n" + exp_txt
    s1 = res["suite1_de"]
    s2 = res["suite2_us"]
    s3 = res["suite3_multipathogen"]

    checks = [
        ("DE normal MS cov 98.4%", f"{100*s1['de_normal_80p']['MS-Conformal']['cov_90']:.1f}\\%"),
        ("DE 16-state normal MS cov 90.7%", f"{100*s1['de_states16_normal_80p']['MS-Conformal']['cov_90']:.1f}\\%"),
        ("DE 14d freeze MS cov 80.7%", f"{100*s1['de_freeze_14d']['arms']['MS-Conformal']['cov_90']:.1f}\\%"),
        ("DE 14d freeze CL cov 20.0%", f"{100*s1['de_freeze_14d']['arms']['CL-7d']['cov_90']:.1f}\\%"),
        ("DE 14d freeze MS RMSE 2,246", f"{s1['de_freeze_14d']['arms']['MS-Conformal']['rmse']:,.0f}".replace(",", "{,}")),
        ("DE 14d freeze CL RMSE 7,116", f"{s1['de_freeze_14d']['arms']['CL-7d']['rmse']:,.0f}".replace(",", "{,}")),
        ("DE 16-state 14d freeze MS cov 83.4%", f"{100*s1['de_states16_freeze_14d']['arms']['MS-Conformal']['cov_90']:.1f}\\%"),
        ("DE -50% drop MS cov 97.8%", f"{100*s1['de_drop_50']['arms']['MS-Conformal']['cov_90']:.1f}\\%"),
        ("US USA 4w freeze MS cov 89.3%", f"{100*s2['usa_freeze_4w']['MS-Conformal']['coverage_90']:.1f}\\%"),
        ("US USA 4w freeze MS RMSE 987", f"{s2['usa_freeze_4w']['MS-Conformal']['rmse']:,.0f}".replace(",", "{,}")),
        ("RSV LA-MS-CUSUM mean w_ww 0.36", f"{s3['RSV A/B']['mean_ww_weight_la']:.2f}"),
        ("DE SARS-CoV-2 mean w_ww 0.80", f"{s3['SARS-CoV-2']['mean_ww_weight_la']:.2f}"),
    ]
    for desc, token in checks:
        if token in combined_text:
            ok(f"Verified paper number ({desc}): {token}")
        else:
            fail(f"Paper number mismatch/missing ({desc}): expected `{token}`")

    # 6. LaTeX hygiene across all .tex files
    tex_files = [
        os.path.join(PAPER_DIR, "paper.tex"),
        os.path.join(PAPER_DIR, "supplementary.tex"),
    ] + [os.path.join(SEC_DIR, fn) for fn in sorted(os.listdir(SEC_DIR)) if fn.endswith(".tex")]
    for tf in tex_files:
        txt = open(tf, "r", encoding="utf-8").read()
        bn = os.path.basename(tf)
        if "**" in txt:
            fail(f"Markdown `**` detected in {bn}")
        elif re.search(r"(?<!\\)(?<!`)`(?!`)", txt):
            fail(f"Stray single backtick detected in {bn}")
        elif any("--" in m.replace(r"\text{--}", "") for m in re.findall(r"(?<!\\)\$[^$]+\$", txt)):
            fail(f"`--` inside inline math detected in {bn}")
        else:
            ok(f"LaTeX hygiene clean: {bn}")

    # 7. BibTeX bijectivity
    bib_txt = open(BIB_PATH, "r", encoding="utf-8").read()
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    cited_keys: set[str] = set()
    for tf in tex_files:
        txt = open(tf, "r", encoding="utf-8").read()
        for grp in re.findall(r"\\cite[tp]?\{([^}]+)\}", txt):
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
