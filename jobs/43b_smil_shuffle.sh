#!/bin/bash
#BSUB -q gpu_short
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_smsh[1-4]%2
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.smsh.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.smsh.err
# SUPERVISED_MIL_PROTOCOL.md check 3: shuffled-label dry run, UNI2-h, TCGA and SR386, n = 100, repeats 0-2.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/supervised_mil.py selftest || exit 1
python idea-stage/supervised_mil.py work --shuffle --short --max-minutes 22
