# Execution and result-verification report

Execution date: 29 Nov 2026. Environment: Linux VM on the user's laptop (2 vCPU, 3.9 GB RAM), Python 3.10.12,
numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, shap 0.49.1, lime 0.2.0.1, streamlit 1.65.0. Seed 42.

## Input files used (all original, unmodified)
* 33 recordings: `CP group/CP_elbow01–10.mat`, `TD group/noCP_elbow01–23.mat` (≈6.3 GB; SHA-256 in `data/raw/manifest.csv`)
* `Participant details_CP group.xlsx`, `Participant details_TD group.xlsx`
* Read for requirements only: `Alekya_ForStudent1doc_HD_EMG_PPT.pptx`, `Alekya_Student1_DetailsWithDataset.pdf`,
  `NeuroResilience_CP_Project_Proposal_Documentation.docx`

## Stages executed on the real data

| Stage | Executed | Verified output |
|---|---|---|
| 01 inventory | ✔ all 33 files, 352 trials, 0 load errors | `dataset_inventory.csv`, `participants.csv` (33/33 IDs matched), `data/raw/manifest.csv` |
| 02 preprocessing | ✔ all 352 trials (5–20 s per participant, peak RSS 0.44 GB) | 352 `.npz` files, 33 per-channel feature tables, 33 metadata JSON |
| 03 features | ✔ 239 ramp trials → 93 participant×level rows | `data/features/*.csv` |
| 04 classification | ✔ 5 feature sets × 6 models, LOPO + bootstrap + repeated CV | `lopo_metrics.csv`, `lopo_predictions.csv` (one prediction per participant per model), 30 `models/*.joblib` |
| 05 permutation & confound | ✔ 6 configs × 200 permutations; QC-residualised model | `permutation_tests.csv`, `qc_residualized_metrics.csv` |
| 06 biomarkers | ✔ 25 group tests, FDR, adjusted p, BBT correlations | `results/metrics/biomarkers/*` |
| 07 torque regression | ✔ 30 within-participant + 33 cross-participant evaluations | `results/metrics/torque_regression/*` |
| 08 SHAP / LIME | ✔ out-of-fold, 3 models × 33 participants | `results/metrics/xai/*`, `results/figures/xai/*` |
| 09 figures | ✔ 41 figures | `results/figures/**` |
| 10 verification | ✔ | `verification_results.json`, `output_manifest.csv` (591 files hashed) |
| Tests | ✔ **31 passed** (21 unit/integration + 10 dashboard pages) | `python -m pytest -q tests` |
| Dashboard | ✔ server started headless, `/_stcore/health` = ok, HTTP 200 | `logs/dashboard_smoke.log` |

## Verification checks (`results/reports/verification_results.json`)
* Raw files unchanged: 33/33 SHA-256 match → **pass**
* Per-channel features recomputed from raw `.mat` for 2 trials (TD and CP) equal the stored values (rtol 1e-4) → **pass**
* LOPO predictions recomputed from scratch for 4 model/feature-set pairs: identical labels, max score difference ≤ 2.2e-16 → **pass**
* All 30 metric rows recomputed from the saved predictions equal the reported metrics → **pass**

## Problems found during execution and how they were fixed
1. **Inconsistent field names** (`EMG_Briceps`, `EMG_Biceps`, `EMG_biceps`, `EMG_triceps`) → 70 load failures in the first
   run → case-insensitive field mapping in `src/io_mat.py`; rerun had 0 failures.
2. **Background processes are killed** when a shell call ends → all long stages made resumable with per-file/per-model caches.
3. **Biased channel QC**: an absolute line-noise-ratio cut-off rejected every channel of low-activation CP trials → replaced by
   within-grid robust criteria; the trial line-noise ratio is kept as a covariate.
4. **Wrong torque baseline for MVC trials** (contraction starts before 4.5 s) → flexion direction disagreed in 14 TD children →
   quietest-1-s baseline for MVC trials; agreement rose to 31/33 (remaining two flagged as label-inconsistent).
5. **MVC not maximal** (ramps up to ~110 % of MVC-trial torque) → normalisation to peak over all trials.
6. pandas attribute clash (`.level`) in two scripts → fixed; random-forest permutation test dropped (cost), documented.

## Results that could not be produced
* Absolute-unit EMG (µV) and torque (Nm) values, motor-unit decomposition, conduction velocity and geometry-based spatial
  maps: units, gain and electrode layout are not documented in the dataset.
* External validation: no independent cohort is available.
* Random-forest permutation p-values (compute budget); bootstrap CIs are reported instead.
