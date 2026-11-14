#!/bin/bash
#BSUB -q gpu_short
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_smw[1-48]%6
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.smw.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.smw.err
# SUPERVISED_MIL_PROTOCOL.md main run (after checks 1-4), claim-based short worker.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/supervised_mil.py work --short --max-minutes 22
