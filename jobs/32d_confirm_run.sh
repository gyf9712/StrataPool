#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 72:00
#BSUB -J crc_conr
#BSUB -o /path/to/crc_wsi_repr/logs/%J.conr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.conr.err
# Main analysis of CONFIRM_CANCER_PROTOCOL.md.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for c in HNSC BLCA; do python idea-stage/confirm_cancer.py run $c > idea-stage/CONFIRM_RUN_$c.txt 2>&1; echo "$c exit $?"; done
