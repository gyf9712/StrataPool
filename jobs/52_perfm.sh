#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_perfm
#BSUB -o /path/to/crc_wsi_repr/logs/%J.perfm.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.perfm.err
# Per-encoder summaries for Figs. 3 and 4 (summaries only).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python paper/figures/perfm_data.py > results/figures_perfm.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
