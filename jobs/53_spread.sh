#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 3:00
#BSUB -J crc_spread
#BSUB -o /path/to/crc_wsi_repr/logs/%J.spread.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.spread.err
# Between-encoder range under mean pooling and stratified readout (summaries only).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python paper/figures/spread_data.py > results/figures_spread.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
