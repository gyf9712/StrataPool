#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 3:00
#BSUB -J crc_supptab
#BSUB -o /path/to/crc_wsi_repr/logs/%J.supptab.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.supptab.err
# Task-level results and TCGA metric sensitivity for the supplement (summaries only, from saved scores).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python paper/figures/supp_tables_data.py > results/figures_supp_tables.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
