#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=32000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_scale
#BSUB -o /path/to/crc_wsi_repr/logs/%J.scale.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.scale.err
# Study-scale counts and per-fit cost (summaries only).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python paper/figures/study_scale.py > results/figures_study_scale.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
