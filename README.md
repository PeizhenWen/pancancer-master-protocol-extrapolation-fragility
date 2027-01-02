# Gaps in Tumor-Specific Evidence for Nine FDA-Approved Tissue-Agnostic Indications

Reproducible Python 3.10 and R 4.5.3 analysis pipeline, publication-validation scripts, figure generators, and frozen analytical outputs accompanying the manuscript above. All analyses rely exclusively on open-access public datasets: ClinicalTrials.gov API v2, US FDA openFDA Structured Product Labeling (Section 14), NCBI PubMed / Europe PMC, and five international cBioPortal pan-cancer genomic cohorts.

## Summary of Audited Data & Dual-Engine Verification

- **Layer A (Master Protocol Registry & Publication Validation):** 487 verified pharmacologic oncology master protocols (2010–2026; mutually exclusive design partition: 35.7% single-arm, 32.0% randomized, 32.2% non-randomized multi-arm), expanded multi-field adjudicated statistical-design coding (9.7% vs 6.0% narrow baseline; 0.4% hierarchical; 0% EXNEX), a seeded 50-trial Europe PMC open-access full-text publication validation subsample (`n = 31` full-text articles; 2×2 breakdown: 5 concordant, 5 full-text-only, 1 registry-only `NCT04229004`, 20 neither), and right-censored Kaplan–Meier / Cox posting-delay modeling anchored to verified actual primary completion dates (`n = 186`; Schoenfeld proportional-hazards tests).
- **Layer B (FDA Tissue-Agnostic Approvals & External Comparators):** Programmatically verified 2026 FDA Section 14 efficacy and duration-of-response (DoR) tables across all nine tissue-agnostic solid-tumor approvals (`N = 1,764`; 144 named cohorts totaling 1,728 patients plus three pooled `'Other'` rows totaling 36 patients), contrasted against restricted multi-histology zenocutuzumab (`N = 113`) and VE-BASKET vemurafenib (`N = 153` named monotherapy cohorts), with quantitative ESMO ETAC-S compliance auditing, DerSimonian–Laird vs exact binomial–normal GLMM heterogeneity modeling, and refined-grid (`481` nodes, `Δθ = 0.025`) Bayesian EXNEX shrinkage across all 144 cohorts.
- **Layer C (Five International Genomic Reference Cohorts):** 78,461 solid-tumor specimens (out of 79,059 sequenced across MSK-IMPACT 50K, China Pan-OrigiMed 2020, TCGA Pan-Cancer Atlas [32 studies], ICGC/TCGA PCAWG, and BCGSC POG570) harmonized to **31 distinct canonical solid-tumor anatomic entities** (explicitly splitting cancer of unknown primary, anal, vulvar/vaginal, mesothelioma, adrenocortical, germ cell, neuroblastoma/PNS, and thymic tumors; mapping peripheral nerve sheath tumors to soft tissue/bone sarcoma per WHO classification matching TCGA and OrigiMed; assigning non-salivary lacrimal gland cancer to unmatchable residual rare solid tumors) under uniform Drugs@FDA-dated prior organ-specific approval exclusions, with a 32-specification multiverse sensitivity suite (including strict in-frame NTRK/RET fusions, original June 2020 KEYNOTE-158 TMB-H `≥10 mut/Mb` vs 2026 `≥13 mut/Mb`, pooled `'Other'` footnote recovery, one-specimen-per-patient MSK-50K deduplication, skeptical NEX priors `logit(0.10–0.25)`, and 10,000-resample label-clustered bootstrap 95% CIs).
- **Dual-Engine Cross-Verification:** 129/129 pre-specified Python 3.10 ↔ R 4.5.3 parity checks passed (`max |Δ| = 0.00188`; EXNEX per-basket `max |Δ| = 0.00005`).

## Repository Contents

### `code/`
- `code/00_step0_probe.py` — Live API schema and cohort availability probe (ClinicalTrials.gov v2, openFDA, cBioPortal).
- `code/01_download_full_data.py` — Reproducible data harvester and SHA-256 archive sealer.
- `code/02_analyze_master_protocols.py` — Primary Python 3.10 tri-layer engine (Layer A census & survival, Layer B FDA SPL parser & EXNEX quadrature, Layer C 31-entity genomic calibration).
- `code/02b_r_glmm_exnex.R` — Independent R 4.5.3 cross-verification engine (`lme4` adaptive Gauss–Hermite GLMM, `survival::cox.zph`, and independent EXNEX quadrature).
- `code/02c_extended_sensitivities.py` — Extended empirical sensitivity engine (ESMO ETAC-S, FDA Section 14 DoR landmarks, strict in-frame NTRK/RET fusions, 2020 vs 2026 KEYNOTE-158 TMB-H, footnote recovery, 1-patient MSK-50K deduplication, skeptical NEX priors, and 10,000-resample label-clustered bootstrapping).
- `code/02d_layerA_publication_validation.py` — Seeded 50-trial PubMed / Europe PMC full-text statistical-plan validation script.
- `code/04_make_figures.py` — Publication figure generator producing Main Figures 1–3 (vector PDF) and Supplementary Figures S1–S4 (300-DPI PNG).

### `results/`
- `results/master_results.json` — Master tri-layer numerical summary and Python–R parity ledger.
- `results/r_cross_verification.json` — Independent R 4.5.3 verification output.
- `results/extended_sensitivities.json` — Complete 32-specification extended sensitivity, ETAC-S, DoR, and bootstrap CI outputs.
- `results/layerA_master_protocols.csv` — Verified 487-trial oncology master-protocol ledger.
- `results/layerA_50trial_publication_validation.csv` — 50-trial PubMed / Europe PMC publication validation audit table.
- `results/basket_cohort_audit.csv` — Full 160-row FDA Section 14 + comparator cohort ledger.
- `results/py_exnex_basket_posteriors.csv` & `results/r_exnex_basket_posteriors.csv` — Complete 144-cohort Python and R EXNEX posterior means and equal-tailed 95% credible intervals.
- `results/cbioportal_5cohort_prevalence.csv`, `results/rsr_histology_audit.csv`, `results/skew_calibration_input.csv`, and `results/multiverse_specs.csv` — 31-entity pan-cancer prevalence, representation skew ratios, calibration inputs, and multiverse specifications.

### `environment/`
- `environment/python_environment.txt` — Exact Python 3.10 package versions.
- `environment/r_session_info.txt` — Exact R 4.5.3 package versions.
- `environment/manifest_sha256.json` — SHA-256 checksums for all repository code/result files and the nine sealed raw public archives.

## Reproduction

1. Install the Python 3.10 and R 4.5.3 dependencies listed in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify repository integrity against `environment/manifest_sha256.json`.
3. To reproduce all figures directly from the frozen `results/` outputs, run:
   ```bash
   python3 code/04_make_figures.py
   ```
4. To reproduce the entire end-to-end pipeline from public APIs into `data_raw/` and `results/`, run `code/01_download_full_data.py`, `code/02_analyze_master_protocols.py`, `Rscript code/02b_r_glmm_exnex.R`, `code/02c_extended_sensitivities.py`, `code/02d_layerA_publication_validation.py`, and `code/04_make_figures.py` sequentially.

## License

Released under the MIT License (see `LICENSE`).
