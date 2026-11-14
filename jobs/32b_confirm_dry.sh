#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 72:00
#BSUB -J crc_cond
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cond.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cond.err
# Dry run for CONFIRM_CANCER_PROTOCOL.md on the cancers already used. Code check, not evidence.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for c in LUAD BRCA; do python idea-stage/confirm_cancer.py dry $c > idea-stage/CONFIRM_DRY_$c.txt 2>&1; echo "$c exit $?"; done
