# Test-gated forward selection for grouped crop-yield data

Analysis code for the manuscript *"Selecting variables that transfer to unseen regions: test-gated forward selection for grouped crop-yield data"*.

TG-FS (test-gated forward selection) adds candidate variables one at a time, as spatial forward selection does, but admits a variable only when a one-sided max-t test on held-out regions shows that it lowers out-of-region prediction error. The test uses ten region-blocked cross-validation partitions, region-level loss reductions weighted by record count, a variance that adds the between-region and between-partition parts, and the maximum over all candidates at the step (Monte Carlo, 20,000 draws). A ForwardStop variant targets the false discovery rate along the selection path.

The test builds on the companion study of model-comparison tests for grouped data (https://github.com/bkpoornimoorthy23-hub/grouped-cv-tests).

## Contents

| File | Manuscript section |
|---|---|
| `scripts/tgfs2.py` | 3.2–3.3: TG-FS, its admission test (`step_tests`), the ablations (`aug_nomax`, `aug_eqw`, `aug_fold`), the earlier one-partition sign-flip rule (`old`) and ForwardStop (`forward_stop`) |
| `scripts/baselines2.py` | 3.4: stability selection with XGBoost and region-blocked half-samples, and Boruta |
| `scripts/tgfs_v1.py` | Earlier TG-FS and the comparison rules (best score under random or blocked CV, one-standard-error rule, lasso stability selection); held-out R² |
| `scripts/calib_beta.py` | 3.5, Table S1: strength of the hard null, the β at which a candidate's expected out-of-region gain is zero |
| `scripts/sim_step.py` | 3.5, 4.1: error rate of one selection step with only useless candidates left (Table 2, Figure 2, Table S2) |
| `scripts/sim_synth2.py` | 3.6, 4.2: selection on synthetic grouped data (cells `signal`, `null`, `signal2000`) (Table 3, Figure 3, Table S3) |
| `scripts/sim_semi2.py` | 3.6, 4.3: semi-synthetic CY-Bench data with a planted signal and planted controls (Table 4, Table S4) |
| `scripts/real_rep2.py` | 3.6, 4.4, 5.3: CY-Bench maize and wheat and FAO data, ten replicates each, with a planted noise column and a planted region label |
| `scripts/summ_step.py`, `summ_select.py`, `summ_real.py` | Summary tables (`step_summary.csv`, `select_synth_summary.csv`, `select_semi_summary.csv`, `select_real_summary.csv`, `select_real_vars.csv`, `select_real_paired.csv`) |
| `scripts/fig_tgfs.py`, `fig_step.py`, `fig_real.py` | Figures 1–4 |
| `scripts/00_build_cybench_season_features.py`, `00_build_fao_model.py` | Input tables (run once) |
| `scripts/run_all.sh` | All runs in order, with the replicate counts used |
| `scripts/config.py`, `scripts/figstyle.py` | Shared paths and figure style |
| `kaggle/run_job.py`, `kaggle/TGFS_paper2_kaggle.ipynb` | Runner used for the selection studies on Kaggle CPU notebooks (jobs 1–5); it first checks that the environment draws the same data, folds and model fits |
| `outputs/` | Result files as reported in the manuscript, one row per replicate and rule |
| `results_v1/` | Results of the earlier rules on the same data sets and seeds, from the earlier study's code; the summaries combine them with the new rows |

## Data (not redistributed here)

1. **CY-Bench:** Kallenberg et al. (2026), *Earth System Science Data* 18, 3997–4018, https://doi.org/10.5194/essd-18-3997-2026; data v1.10, https://doi.org/10.5281/zenodo.17279151 (EUPL-1.2). Unzip `cybench-data.zip` into `work/.cache/cybench/` and run `python scripts/00_build_cybench_season_features.py` once.
2. **FAO-based yield data:** the `yield_df.csv` compilation of FAOSTAT yields and pesticide use with country climate records, from the Kaggle "Crop yield prediction dataset" (R. Patel). Save it as `work/.cache/ext/cyp/yield_df.csv` and run `python scripts/00_build_fao_model.py` once.

`WORK_DIR`, `OUTPUT_DIR` and `V1_DIR` override the `work/`, `outputs/` and `results_v1/` folders.

## Running

```bash
pip install -r requirements.txt
bash scripts/run_all.sh
```

Each simulation script appends one row per replicate and rule to a CSV in `outputs/` and skips rows already saved, so an interrupted run resumes. On one core a TG-FS run takes about 8 minutes per synthetic replicate and 5–45 minutes per real-data replicate (FAO to CY-Bench maize); `kaggle/run_job.py N` runs job N on four cores.

All models are XGBoost with 100 trees, maximum depth 4 and learning rate 0.1, one thread. Seeds are fixed per replicate, so the scripts reproduce the reported numbers; the summary scripts rebuild the manuscript's tables exactly from the files in `outputs/` and `results_v1/`.

Tested versions: Python 3.13 with NumPy 2.5.3, pandas 3.0.5 and SciPy 1.18.1, and on Kaggle with NumPy 2.1.3, pandas 2.3.3 and SciPy 1.16.3; both with scikit-learn 1.9.1 and XGBoost 3.4.1, which gave identical data, folds and fits.

## Licence

Code: MIT (see `LICENSE`). Data remain under their own licences listed above.
