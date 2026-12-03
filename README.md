# Dual-Bank Multi-Source Conformal Nowcasting & Lag-Adaptive Resurgence Detection

Official standalone codebase and manuscript for *"Dual-Bank Multi-Source Conformal Nowcasting and Lag-Adaptive Resurgence Detection under Clinical Reporting Outages"*.

## Core Contributions

1. **Strictly Causal Wastewater Ingestion ($\delta_{\mathrm{pub}} = 7$\,d):** Uses raw weekly wastewater viral concentration logs from Germany RKI AMELAG and U.S. CDC NWSS without any non-causal centered smoother (`vorhersage`, LOESS, or full-sample GAMs).
2. **Dual-Bank Regime-Switched Conformal Inference (`MS-Conformal`):**
   - **Normal Regime ($s_c = 0$):** Residual-space clinical-wastewater ridge blend (`WW-CL`) paired with an adaptive clinical conformal bank $\mathcal{B}_{\mathrm{cl}}$ and decoupled post-horizon tail compensation ($S_c^{(H)} \to S_c^{\mathrm{final}}$).
   - **Clinical Outage / Collapse Regime ($s_c \in \{1, 2\}$):** Weekday-gated dead-day inflow CUSUM ($s_c = 1$) and wastewater-vs-clinical discrepancy CUSUM ($s_c = 2$, recovering completeness $\hat{\rho}_c$) switch prediction to a local-anchor wastewater growth bridge paired with a disjoint horizon-binned conformal bank $\mathcal{B}_{\mathrm{ww}}(\Delta_c)$.
3. **Lag-Adaptive Multi-Source Resurgence Detection (`LA-MS-CUSUM`):** Dynamically estimates trailing 32-week wastewater-to-clinical cross-correlation to weight wastewater highly where it leads hospitalizations (SARS-CoV-2: DE `0.80`, US `0.73`) and compress it where pediatric consultations lead (RSV: `0.36`).

## Key Reproducible Results (`results/multisource_formal_results.json`)

| Panel & Regime | Comparator (`CL-7d` / `Emp-Roll` / `CL-Hold`) | `MS-Conformal` |
|---|---|---|
| DE National Normal ($80{+}$d, $n=901$) | `CL-7d`: 98.6% cov / 694 RMSE | **98.4%** cov / 712 RMSE |
| DE National 14d $r=0$ Freeze (10 eps) | `CL-7d`: 20.0% / 7,116; `Emp-Roll(365)`: 5.7% / 7,143 | **80.7%** cov / **2,246** RMSE (-68.4%) |
| DE National $-50\%$ Ascertainment (8 eps) | `Emp-Roll(365)`: 0.0% / 2,913; `Freeze-Hold`: 29.5% / 2,844 | **97.8%** cov / **1,868** RMSE ($\hat{\rho}=0.50$) |
| DE All 16 States 14d Freeze (80 eps) | `CL-7d`: 27.1% / 442; `Emp-Roll(365)`: 11.1% / 446 | **83.4%** cov / 274 RMSE |
| DE All 16 States $-50\%$ Drop (80 eps) | `CL-7d`: 67.7% / 245; `Emp-Roll(365)`: 11.4% / 268 | **91.8%** cov / 291 RMSE |
| US National 4w Freeze (CDC NWSS+NHSN) | `CL-Hold`: 96.4% / 2,588; `WW-Only`: 82.1% / 4,419 | **89.3%** cov / **987** RMSE (-61.9%) |
| US National $-50\%$ Ascertainment | `CL-Hold`: 10.7% / 5,612 | **89.3%** cov / **987** RMSE (-82.4%) |

## Repository Structure

```text
multisource-ww-surveillance/
├── code/
│   ├── stage_data.py              # Rebuilds standalone DE-16 & US-18 archives + SHA-256 manifest
│   └── verify_paper_numbers.py    # Audits JSON (0 NaN/Inf), SHA-256, figures, tables, & BibTeX
├── data/
│   ├── data_manifest.json         # Exact SHA-256 provenance digests
│   ├── de_multisource_triangles.npz
│   ├── us_cdc_multisource.npz
│   ├── amelag_aggregierte_kurve.tsv
│   ├── Aktuell_Deutschland_COVID-19-Hospitalisierungen.csv
│   ├── IfSG_Influenzafaelle.tsv
│   └── ARE-Konsultationsinzidenz.tsv
├── experiments/
│   └── run_all_experiments.py     # Full 4-suite benchmark + 5 PNG/PDF figures + 8 LaTeX tables
├── paper/
│   ├── paper.tex                  # Main manuscript (XeLaTeX + BibTeX)
│   ├── supplementary.tex          # Full mathematical proofs & Tables S1–S4
│   ├── references.bib
│   ├── figures/                   # fig_01..05 (.png & .pdf)
│   ├── sections/                  # abstract, introduction, related_work, methods, theory, ...
│   └── tables/                    # table_1..4, table_s1..s4
├── results/
│   └── multisource_formal_results.json
├── src/
│   ├── data_loader.py             # Standalone causal data loaders (0 smoother leakage)
│   ├── metrics.py                 # Coverage, RMSE, log-ratio error, Pinball-95
│   ├── models.py                  # Dual-Bank MS-Conformal, monitors, comparators, LA-MS-CUSUM
│   ├── stats_bootstrap.py         # Paired 28d/84d moving-block bootstrap CIs
│   └── ww_features.py             # Strictly causal backward wastewater features
├── tests/
│   └── test_multisource.py        # 18 unit tests covering causality, theorems & real data
├── LICENSE
├── reproduce.py                   # One-command full reproduction & verification
├── requirements.txt
└── requirements-lock.txt
```

## Quick Reproduction

```bash
pip install -r requirements-lock.txt
python reproduce.py
```

To verify data digests, run all 18 unit tests, and audit all manuscript tables/figures against the pre-computed formal results in seconds:

```bash
python reproduce.py --skip-experiments
```
