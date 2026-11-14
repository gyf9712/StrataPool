#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_partq
#BSUB -o /path/to/crc_wsi_repr/logs/%J.partq.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.partq.err
# Shuffled-label checks for PARTITION_PRIOR_PROTOCOL.md items 0 and 1. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
python idea-stage/partition_pilot.py qc > idea-stage/PARTITION_QC.txt 2>&1
