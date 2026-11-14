#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_newq
#BSUB -o /path/to/crc_wsi_repr/logs/%J.newq.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.newq.err
# Task counts and shuffled-label checks for NEW_CANCER_PROTOCOL.md. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
for c in LUAD BRCA; do python idea-stage/new_cancer.py qc $c > idea-stage/NEW_QC_$c.txt 2>&1; done
