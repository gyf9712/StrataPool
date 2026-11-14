#!/bin/bash
#BSUB -q gpu_short
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_smck
#BSUB -o /path/to/crc_wsi_repr/logs/%J.smck.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.smck.err
# SUPERVISED_MIL_PROTOCOL.md checks 1-2: self test and smoke (training-part AUC only).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/supervised_mil.py selftest > idea-stage/SMIL_SMOKE.txt 2>&1 && python idea-stage/supervised_mil.py smoke >> idea-stage/SMIL_SMOKE.txt 2>&1; echo "exit $?"
