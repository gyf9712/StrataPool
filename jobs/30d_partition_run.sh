#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 48:00
#BSUB -J crc_partr
#BSUB -o /path/to/crc_wsi_repr/logs/%J.partr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.partr.err
# Items 0 and 1 of PARTITION_PRIOR_PROTOCOL.md.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
python idea-stage/partition_pilot.py > idea-stage/PARTITION_PILOT.txt 2>&1
