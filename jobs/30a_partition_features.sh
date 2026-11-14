#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_partf
#BSUB -o /path/to/crc_wsi_repr/logs/%J.partf.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.partf.err
# K-means partitions for PARTITION_PRIOR_PROTOCOL.md item 1, then the label-shuffled checks of items 0 and 1. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
python idea-stage/partition_features.py > idea-stage/PARTITION_FEATURES.txt 2>&1
