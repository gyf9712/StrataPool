#!/bin/bash
#BSUB -q gpu_short
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_mxw[1-40]%8
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mxw.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mxw.err
# MIL_REPEATS_ADDENDUM.md: claim-based short worker for the extra n = 50 repeats.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/mil_ext.py work --max-minutes 22
