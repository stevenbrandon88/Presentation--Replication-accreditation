# Design Quality and Development Project Outcomes

**Replication Repository**

Steven Brandon | QUT & Griffith University | [SSRN 7801909](https://ssrn.com/abstract=7801909)  
Supervised by Professor Brendan Mackey (IPCC AR7 Review Editor)

---

## Quick Start

```bash
pip install -r requirements.txt

# Reproduce every claim in the presentation (~60s)
python scripts/replicate_all.py

# Run the full econometric test battery (~30s, 26 tests)
cd scripts
python 99_run_all.py

# Run individual tests
python 99_run_all.py 01 05 08

# List all available tests
python 99_run_all.py --list
```

---

## Repository Structure

```
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── ieg_world_bank_project_performance_ratings_01172026.csv   ← primary IEG dataset
│   ├── IEG_ICRR_PPAR_Ratings_20251215.xlsx                       ← IEG ratings (xlsx)
│   ├── all.xlsx                                                   ← World Bank Projects API
│   ├── aer2024_successratedatabase.xlsx                          ← ADB IED 2024
│   └── aer2023_successratedatabase.xlsx                          ← ADB IED 2023
├── scripts/
│   ├── data_loader_00.py           ← shared data loader (imported by all tests)
│   ├── 01_primary_finding.py       ← headline OR, success rates, confidence intervals
│   ├── 02_ols_country_fe.py        ← OLS with country fixed effects, cluster-robust SEs
│   ├── 03_oster_delta.py           ← Oster (2019) omitted variable bias test
│   ├── 04_within_group.py          ← within-country-pair analysis
│   ├── 05_placebo_test.py          ← placebo / permutation falsification
│   ├── 06_universality.py          ← subgroup analysis: sectors, regions, decades, FCS
│   ├── 07_dose_response.py         ← sigmoid dose-response relationship
│   ├── 08_e_value.py               ← E-value sensitivity (VanderWeele & Ding)
│   ├── 09_leave_one_out.py         ← leave-one-out country sensitivity
│   ├── 10_sids_analysis.py         ← Small Island Developing States
│   ├── 11_dataset_summary.py       ← descriptive statistics
│   ├── 12_temporal_trend.py        ← temporal strengthening analysis
│   ├── 13_logit_probit.py          ← logit / probit / LPM comparison
│   ├── 14_heteroskedasticity.py    ← Breusch-Pagan, White, Durbin-Watson
│   ├── 15_rosenbaum_bounds.py      ← Rosenbaum selection-bias bounds
│   ├── 16_roc_auc_cross_validation.py  ← ROC-AUC, k-fold cross-validation
│   ├── 17_bayes_factor.py          ← Bayes Factor, posterior probability
│   ├── 18_specification_curve.py   ← specification / multiverse analysis
│   ├── 19_ramsey_reset.py          ← Ramsey RESET, link test, Chow test
│   ├── 20_covid_natural_experiment.py  ← COVID-19 natural experiment
│   ├── 21_fcs_coupled_systems.py   ← FCS coupled-systems deep dive
│   ├── 22_residual_diagnostics.py
│   ├── 23_influence_diagnostics.py
│   ├── 24_advanced_specification.py
│   ├── 25_iv_estimation.py
│   ├── 26_iv_sensitivity_and_placebo.py
│   ├── 99_run_all.py               ← master test runner (all 26 tests)
│   └── replicate_all.py            ← monolithic presentation replication script
└── outputs/                        ← generated files appear here
```

---

## Claim → Evidence Map

Every number in the presentation traces directly to a dataset and script section.

| Slide | Claim | Dataset | Script | Result |
|-------|-------|---------|--------|--------|
| 7 | High QE success rate | IEG | `replicate_all.py §2` | **95.0%** (N=4,199) |
| 7 | Low QE success rate | IEG | `replicate_all.py §2` | **24.9%** (N=1,175) |
| 7 | Odds ratio | IEG | `replicate_all.py §2` | **56.7** (95% CI: 46.8–68.7) |
| 7 | Gap | IEG | `replicate_all.py §2` | **70.0 pp** |
| 8 | OR by decade | IEG | `replicate_all.py §3` | 6.8 → 17.9 → 147.4 → **726.8** |
| 8 | ICRR vs PPAR | IEG | `replicate_all.py §3` | OR 57.1 vs 52.4 |
| 9 | ADB gap | ADB IED | `replicate_all.py §4` | **59.9 pp** |
| 9 | ADB OR | ADB IED | `replicate_all.py §4` | **16.1** |
| 9 | ADB correlation | ADB IED | `replicate_all.py §4` | r = **0.521** (vs WB 0.675) |
| 9 | Combined N | IEG + ADB | `replicate_all.py §4` | **12,649** |
| 6 | Placebo (own vs next) | IEG | `replicate_all.py §5a` | r = 0.675 vs **0.078** |
| 6 | IV first stage F | IEG | `replicate_all.py §5b` | **7,060** |
| 6 | IV vs OLS difference | IEG | `replicate_all.py §5b` | −15.7% |
| 10 | Size → QE R² | IEG + API | `replicate_all.py §6a` | **1.4%** |
| 10 | Attenuation after controls | IEG + API | `replicate_all.py §6b` | **0.5%** |
| 10 | All sectors OR > 1 | IEG | `replicate_all.py §6f` | **YES** (12/12) |
| 10 | All regions OR > 1 | IEG | `replicate_all.py §6g` | **YES** (8/8) |
| 11 | Cost per success ratio | IEG + API | `replicate_all.py §7` | **2.4×** |
| 11 | Failed extractive total | IEG + API | `replicate_all.py §7` | **$73.9B** |

---

## Datasets

| File | Source | Records | Description |
|------|--------|---------|-------------|
| `ieg_world_bank_project_performance_ratings_01172026.csv` | World Bank IEG | 12,328 | QE, Outcome, QS, M&E, Bank Performance ratings |
| `IEG_ICRR_PPAR_Ratings_20251215.xlsx` | World Bank IEG | 10,752 | Same data in xlsx format |
| `all.xlsx` | World Bank Projects API | 27,750 | Commitments, lending instrument, dates |
| `aer2024_successratedatabase.xlsx` | ADB IED | ~1,400 | AER 2024: Relevance, Effectiveness, Efficiency, Sustainability |
| `aer2023_successratedatabase.xlsx` | ADB IED | ~1,300 | AER 2023: Same structure, deduplicated |

### Where to Download Data

- **IEG ratings**: https://ieg.worldbankgroup.org/data
- **WB Projects API**: https://projects.worldbank.org/en/projects-operations/projects-list
- **ADB IED**: https://www.adb.org/documents/series/annual-evaluation-review (AER appendix)

All datasets are publicly available. No proprietary data used.

---

## Variable Definitions

### World Bank (IEG)

| Variable | Role | Scale | Binary Threshold |
|----------|------|-------|-----------------|
| Quality at Entry (QE) | **Predictor (X)** | 6-point: HU, U, MU, MS, S, HS | High = S/HS (≥5); Low = U/HU (≤2) |
| Outcome | **Response (Y)** | 6-point: HU, U, MU, MS, S, HS | Success = MS/S/HS (≥4) |

### Asian Development Bank (IED)

| Variable | Role | Scale | Binary Threshold |
|----------|------|-------|-----------------|
| Relevance | **Predictor (X)** | 4-point: I, LtR, R, HR | High = R/HR (≥3); Low = LtR/I (≤2) |
| Effectiveness | **Response (Y)** | 4-point: Ie, LtE, E, HE | Success = E/HE (≥3) |

**Key distinction**: ADB uses explicitly separate constructs — Relevance (design quality) and Effectiveness (outcome) — rated independently. World Bank QE and Outcome are both rated by IEG evaluators, raising a potential halo bias concern. The ADB replication addresses this by showing a consistent pattern with structurally separated measures.

---

## Identification Strategy

| Concern | Test | Key Statistic |
|---------|------|---------------|
| Halo bias | ADB replication with separate constructs | Gap: 59.9pp vs WB 70.0pp |
| Budget confounding | WB Projects API merge: size → QE regression | R² = 1.4% |
| Omitted variables | Partial correlation controlling for budget | 0.5% attenuation |
| Reverse causality | IV: sector-decade QE norms as instrument | F = 7,060 |
| Measurement artefact | Placebo: QE → *next* project in same region | r = 0.078 vs own r = 0.675 |
| Context dependence | Stratification across 12 sectors, 8 regions, 4 decades, 5 quintiles | All OR > 1 |

---

## Requirements

```
Python 3.8+
openpyxl      (required)
numpy         (recommended)
scipy         (recommended)
```

```bash
pip install -r requirements.txt
```

No paid software. No proprietary packages.

---

## Contact

Steven Brandon  
steven.brandon@connect.qut.edu.au  
SSRN: https://ssrn.com/abstract=7801909  
Supervisor: Professor Brendan Mackey, Griffith University (IPCC AR7 Review Editor)
