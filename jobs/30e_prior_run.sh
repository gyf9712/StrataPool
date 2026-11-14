#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 48:00
#BSUB -J crc_priorr
#BSUB -o /path/to/crc_wsi_repr/logs/%J.priorr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.priorr.err
# Item 2 of PARTITION_PRIOR_PROTOCOL.md.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
python idea-stage/prior_pilot.py > idea-stage/PRIOR_PILOT.txt 2>&1
