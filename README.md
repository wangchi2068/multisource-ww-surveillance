# Dual-Bank Multi-Source Conformal Nowcasting under Clinical Reporting Outages and Ascertainment Collapses

Official standalone codebase and manuscript for *"Dual-Bank Multi-Source Conformal Nowcasting under Clinical Reporting Outages and Ascertainment Collapses"*.

## Core Contributions

1. **Strictly Causal Wastewater Ingestion ($\delta_{\mathrm{pub}} = 7$\,d):** Uses raw weekly wastewater viral concentration logs from Germany RKI AMELAG (aligned forward to canonical week-ending Wednesday) and U.S. CDC NWSS ($1$-week publication lag), discarding all upstream centered smoothers (`vorhersage`, LOESS, full-archive GAMs).
2. **Dual-Bank Regime-Switched Conformal Inference (`MS-Conformal`):**
   - **Healthy Regime ($s_c = 0$):** Two-feature residual-space clinical-wastewater blend (`WW-CL`) paired with a two-sided $\alpha$-space adaptive clinical bank $\mathcal{B}_{\mathrm{cl}}$ and decoupled symmetric post-horizon tail compensation ($S_c^{(H)} \to S_c^{\mathrm{final}}$).
   - **Outage / Collapse Regime ($s_c \in \{1, 2\}$):** A weekday-paused dead-day inflow CUSUM ($s_c = 1$) and a $14$-day wastewater-adjusted step-change persistence monitor ($s_c = 2$, estimating completeness $\hat{\rho}_c$) roll the clinical anchor strictly back prior to degradation, extrapolate via causal shrinkage wastewater elasticity $\hat{\beta}_c \in [0, 1.05]$, and switch uncertainty calibration to a disjoint $5$-bin horizon-indexed conformal bank $\mathcal{B}_{\mathrm{ww}}(\Delta_c)$.
3. **Multi-Pathogen Portability & Shrinkage Protection:** Causal shrinkage $\hat{\beta}$ extracts early-warning value where wastewater leads hospitalizations (DE & US SARS-CoV-2) while automatically damping wastewater noise where clinical sentinel visits lead aggregate wastewater (DE pediatric RSV: $\hat{\beta} = 0.11$).

## Key Reproducible Results (`results/multisource_formal_results.json`)

| Panel & Regime | Comparator (`CL-7d` / `Emp-Roll` / `CL-Hold`) | `MS-Conformal` |
|---|---|---|
| DE National Normal ($80{+}$d, $n=901$) | `CL-7d`: 85.8% / 680 RMSE; `Emp-Roll`: 90.7% / 664 | **89.5%** cov / **664** RMSE (0.00% false switch) |
| DE National 14d $r=0$ Freeze (10 eps) | `CL-7d`: 5.7% / 7,119; `Freeze-Hold`: 77.9% / 2,093 | **86.4%** cov / **2,076** RMSE (-70.8%) |
| DE National $-70\%$ Ascertainment (8 eps) | `CL-7d`: 0.0% / 3,896; `Emp-Roll`: 0.0% / 4,023 | **65.6%** cov / **2,946** RMSE (100% det) |
| DE All 16 States Normal ($n=11{,}968$) | `CL-7d`: 85.0% / 79; `WW-CL`: 85.8% / 86 | **85.8%** cov / 92 RMSE (2.80% false switch) |
| DE All 16 States 14d Freeze (80 eps) | `CL-7d`: 12.5% / 443; `Freeze-Hold`: 67.9% / 212 | **71.2%** cov / **182** RMSE |
| US National 4w Freeze (1w NWSS lag) | `CL-Hold`: 96.4% / 2,588; `WW-Only`: 64.3% / 5,036 | **96.4%** cov / **1,089** RMSE (-57.9%) |
| US 17 Pooled States 4w Freeze | `CL-Hold`: 89.7% / 143; `WW-Only`: 82.3% / 272 | **88.5%** cov / **106** RMSE (-26.0%) |
| US National $-50\%$ Ascertainment | `CL-Hold`: 17.9% / 5,612 | **85.7%** cov (5,382 RMSE; LRE `0.69 -> 0.34`) |

## Repository Structure

```text
multisource-ww-surveillance/
├── code/
│   ├── stage_data.py              # Cross-platform archiver & forward Wed alignment + SHA-256 manifest
│   └── verify_paper_numbers.py    # Audits JSON (0 NaN/Inf), SHA-256, figures, tables, refs & BibTeX
├── data/
│   ├── data_manifest.json         # Exact SHA-256 provenance digests (6 datasets)
│   ├── de_multisource_triangles.npz
│   ├── us_cdc_multisource.npz
│   ├── amelag_aggregierte_kurve.tsv
│   ├── Aktuell_Deutschland_COVID-19-Hospitalisierungen.csv
│   ├── IfSG_Influenzafaelle.tsv
│   └── ARE-Konsultationsinzidenz.tsv
├── experiments/
│   └── run_all_experiments.py     # Full 4-suite benchmark + 5 PNG/PDF figures + 8 LaTeX tables
├── paper/
│   ├── paper.pdf                  # Compiled main manuscript (XeLaTeX + BibTeX)
│   ├── paper.tex
│   ├── supplementary.pdf          # Compiled proofs & sensitivity tables S1–S4
│   ├── supplementary.tex
│   ├── references.bib
│   ├── figures/                   # fig_01..05 (.png & .pdf)
│   ├── sections/                  # abstract, introduction, related_work, methods, theory, ...
│   └── tables/                    # table_1..4, table_s1..s4
├── results/
│   └── multisource_formal_results.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Standalone causal data loaders (0 smoother leakage)
│   ├── metrics.py                 # Pinball loss, coverage, RMSE, MAE, log-ratio error
│   ├── models.py                  # Dual-Bank MS-Conformal, monitors, weekly US/multi-pathogen engine
│   ├── stats_bootstrap.py         # Circular block & episode-clustered paired bootstrap CIs
│   └── ww_features.py             # Strictly causal backward wastewater features
├── tests/
│   └── test_multisource.py        # 22 unit tests covering causality, Prop 1–3, Thm 1 & real data
├── LICENSE
├── reproduce.py                   # One-command full reproduction & verification
├── requirements.txt
└── requirements-lock.txt
```

## Prerequisites & Quick Reproduction

- Python 3.11+ (`pip install -r requirements-lock.txt`)
- TeX Live / MiKTeX with `xelatex` and `bibtex` (optional, for recompiling PDFs)

```bash
python reproduce.py
```

To verify all SHA-256 digests, run all 22 strict unit tests, and audit all manuscript numbers, tables, figures, and cross-references against pre-computed formal results in seconds:

```bash
python reproduce.py --skip-experiments
```
