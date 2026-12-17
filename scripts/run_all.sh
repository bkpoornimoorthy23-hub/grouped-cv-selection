#!/usr/bin/env bash
# All Paper 2 runs in order, with the replicate counts used in the manuscript.
# Every simulation script appends one row per replicate (and rule) to a CSV in outputs/ and skips rows already
# saved, so an interrupted run resumes. Single-core times per replicate are given; the selection studies were run
# on Kaggle CPU notebooks with kaggle/run_job.py (jobs 1-5), which gives the same rows.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 0. Input data (once): CY-Bench season table and FAO model table (see README)
[ -f "${WORK_DIR:-../work}/.cache/cybench/cybench_season_features.csv" ] || python 00_build_cybench_season_features.py
[ -f "${WORK_DIR:-../work}/.cache/ext/fao_model.pkl" ] || python 00_build_fao_model.py

# 1. Hard-null strength: candidate gain against beta (Section 3.4)
python calib_beta.py 400 20 0.04,0.07,0.10,0.13,0.16
python calib_beta.py 4000 10 0.02,0.04,0.06,0.08

# 2. One-step calibration (Section 4.1, Table 1, Figure 2): 200 replicates per cell
python sim_step.py 400 null 0:200
python sim_step.py 4000 null 0:200
python sim_step.py 400 hard 0:200 0.09
python sim_step.py 4000 hard 0:200 0.05
python summ_step.py

# 3. Selection on synthetic data (Section 4.2): 40 replicates with signals, 40 under the global null, 20 with 2,000 regions
python sim_synth2.py signal 0:40
python sim_synth2.py null 0:40
python sim_synth2.py signal2000 0:20

# 4. Semi-synthetic CY-Bench data (Section 4.3): 40 replicates
python sim_semi2.py 0:40
python summ_select.py

# 5. Real data (Section 4.4): 10 replicates each of CY-Bench maize, CY-Bench wheat and FAO
for ds in maize wheat fao; do python real_rep2.py "$ds" 0:10; done
python summ_real.py

# 6. Figures 1-4
python fig_tgfs.py
python fig_step.py
python fig_real.py
