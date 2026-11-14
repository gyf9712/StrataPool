#!/bin/bash
#BSUB -q compbio
#BSUB -n 16
#BSUB -R "rusage[mem=2500] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_blackf[1-4]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.blackf.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.blackf.err
# Full-resolution black shares for every SR386 tile. Safe to rerun: finished slides are skipped.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python idea-stage/external_black_mask.py extract --shard $((LSB_JOBINDEX - 1)) --shards 4 --workers 16
