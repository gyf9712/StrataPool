#!/bin/bash
#BSUB -q compbio
#BSUB -n 16
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_ideap
#BSUB -o /path/to/crc_wsi_repr/logs/%J.ideap.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.ideap.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python idea-stage/idea_pilot.py "$@" > idea-stage/PILOT_RESULTS.txt 2>&1
