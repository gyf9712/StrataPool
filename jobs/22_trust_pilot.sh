#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_trust
#BSUB -o /path/to/crc_wsi_repr/logs/%J.trust.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.trust.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/trust_pilot.py > idea-stage/TRUST_PILOT.txt 2>&1
