#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 72:00
#BSUB -J crc_newr
#BSUB -o /path/to/crc_wsi_repr/logs/%J.newr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.newr.err
# Main analysis of NEW_CANCER_PROTOCOL.md.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for c in LUAD BRCA; do python idea-stage/new_cancer.py run $c > idea-stage/NEW_RUN_$c.txt 2>&1; echo "$c exit $?"; done
