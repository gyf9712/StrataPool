#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_newg
#BSUB -o /path/to/crc_wsi_repr/logs/%J.newg.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.newg.err
# Partitions and label-free checks for NEW_CANCER_PROTOCOL.md. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
for c in LUAD BRCA; do python idea-stage/new_cancer.py features $c > idea-stage/NEW_FEATURES_$c.txt 2>&1; done
