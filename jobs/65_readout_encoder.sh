#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_rve
#BSUB -o /path/to/crc_wsi_repr/logs/%J.rve.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.rve.err
# Readout effect against encoder effect from saved scores (summaries and Fig. 5).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python paper/figures/readout_vs_encoder.py > results/figures_readout_encoder.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
