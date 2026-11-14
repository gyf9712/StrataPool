#!/bin/bash
#BSUB -q gpu_short
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_mx2w[1-12]%6
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mx2w.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mx2w.err
# MIL_REPEATS_ADDENDUM.md step 2: claim-based short worker, six ABMIL units.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/mil_ext2.py work --max-minutes 22
