# Dual-Bank Regime-Switched Conformal Nowcasting under Clinical Reporting Outages: Integrity Monitoring, Anchor Rollback, and Shrinkage Wastewater Bridging

Official standalone codebase and manuscript for *"Dual-Bank Regime-Switched Conformal Nowcasting under Clinical Reporting Outages: Integrity Monitoring, Anchor Rollback, and Shrinkage Wastewater Bridging"*.

## Core Two-Layer Architecture

1. **Primary Structural Defense (Integrity Monitor + Anchor Rollback + 5-Bin Conformal Bank):**
   - **Healthy Regime ($s_c = 0$):** Two-feature residual-space clinical-wastewater blend (`WW-CL`) paired with a two-sided $\alpha$-space clinical bank $\mathcal{B}_{\mathrm{cl}}$ and symmetric post-horizon tail compensation ($S_c^{(H)} \to S_c^{\mathrm{final}}$).
   - **Outage / Collapse Monitors ($s_c \in \{1, 2\}$):** A weekday-paused dead-day inflow CUSUM ($s_c = 1$) and a $14$-day wastewater-adjusted step-change persistence monitor ($s_c = 2$) roll the healthy anchor back prior to onset and switch uncertainty calibration to a disjoint $5$-bin horizon-indexed conformal bank $\mathcal{B}_{\mathrm{ww}}(\Delta_c)$ updated causally from both historical re-extractions and matured outage errors.
2. **Dynamic Exogenous Refinement (Causal Shrinkage Wastewater Bridging):**
   - Strictly causal raw wastewater logs ($\delta_{\mathrm{pub}} = 7$\,d in DE; $1$\,w in US CDC NWSS; zero upstream centered smoothers) drive local-anchor growth extrapolation damped by causal ridge elasticity $\hat{\beta}_c \in [0, 1.05]$—sharpening multi-week bridging on SARS-CoV-2 while compressing weight on trailing pediatric RSV ($\hat{\beta} = 0.11$).

## Key Reproducible Results (`results/multisource_formal_results.json`, Unified Common Masks)

| Panel & Regime | `CL-7d` / `CL-Hold` | Monitor + Hold (`Freeze-Hold`) | Full `MS-Conformal` (+ WW Bridge) |
|---|---|---|---|
| DE National Normal ($n=890$ common days) | `CL-7d`: 85.8% / 673 RMSE | **91.0%** / **658** RMSE | **89.7%** / **658** RMSE (0.00% false switch) |
| DE National 14d $r=0$ Freeze (10 eps) | `CL-7d`: 5.7% / 7,119 | 77.9% / 2,028 (LRE 0.29) | **86.4%** cov / **1,992** RMSE (**0.23** LRE) |
| DE National $-70\%$ Ascertainment (8 eps) | `CL-7d`: 0.0% / 3,896 | 63.8% / 2,955 | **67.0%** cov / **2,857** RMSE (100% det) |
| DE All 16 States Normal ($n=11,935$) | `CL-7d`: 85.0% / 79 | 85.4% / 96 | 85.8% / 91 RMSE (2.80% false switch) |
| DE All 16 States 14d Freeze (80 eps) | `CL-7d`: 12.5% / 443 | 68.3% / 198 | **71.4%** cov / **177** RMSE |
| US National 4w Freeze ($n=28, G=7$, 1w lag) | `CL-Hold`: 96.4% / 2,588 | -- | **96.4%** cov / **1,089** RMSE (wild CI $[-0.0140,-0.0039]$) |
| US 17 Pooled States 4w Freeze ($n=468, G=7$) | `CL-Hold`: 89.7% / 143 | -- | **88.5%** cov / **106** RMSE (wild CI $[-0.0068,-0.0003]$) |
| US National $-50\%$ Drop ($n=28, G=7$) | `CL-Hold`: 17.9% / 5,612 | -- | **85.7%** cov / 5,382 RMSE (LRE `0.69 -> 0.34`) |

## Repository Structure

```text
multisource-ww-surveillance/
├── code/
│   ├── stage_data.py              # Cross-platform archiver & forward Wed alignment + SHA-256 manifest
│   └── verify_paper_numbers.py    # Audits JSON (0 NaN/Inf), SHA-256, figures, 9 tables & BibTeX
├── data/
│   ├── data_manifest.json         # Exact SHA-256 provenance digests (6 datasets)
│   ├── de_multisource_triangles.npz
│   ├── us_cdc_multisource.npz
│   ├── amelag_aggregierte_kurve.tsv
│   ├── Aktuell_Deutschland_COVID-19-Hospitalisierungen.csv
│   ├── IfSG_Influenzafaelle.tsv
│   └── ARE-Konsultationsinzidenz.tsv
├── experiments/
│   └── run_all_experiments.py     # 4-suite experiments + 5 PNG/PDF figures + 9 LaTeX tables
├── paper/
│   ├── paper.pdf                  # Compiled main manuscript (XeLaTeX + BibTeX)
│   ├── paper.tex
│   ├── supplementary.pdf          # Compiled proofs & sensitivity tables S1–S5
│   ├── supplementary.tex
│   ├── references.bib
│   ├── figures/                   # fig_01..05 (.png & .pdf)
│   ├── sections/                  # abstract, introduction, related_work, methods, theory, ...
│   └── tables/                    # table_1..4, table_s1..s5
├── results/
│   └── multisource_formal_results.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Standalone causal data loaders (0 smoother leakage)
│   ├── metrics.py                 # Pinball loss, coverage, RMSE, MAE, log-ratio error
│   ├── models.py                  # Dual-Bank MS-Conformal, monitors, weekly bridging suite
│   ├── stats_bootstrap.py         # Circular block, cluster-t & Rademacher wild-cluster CIs
│   └── ww_features.py             # Strictly causal backward wastewater features
├── tests/
│   └── test_multisource.py        # 24 unit tests covering causality, Prop 1–3, Thm 1 & real data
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

To verify all SHA-256 digests, run all 24 strict unit tests, and audit all manuscript numbers, 9 tables, 5 figures, and cross-references against pre-computed formal results in seconds:

```bash
python reproduce.py --skip-experiments
```
