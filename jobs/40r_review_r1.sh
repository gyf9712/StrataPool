#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_rv1
#BSUB -o /path/to/crc_wsi_repr/logs/%J.rv1.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.rv1.err
# External review round 1: extra ridge arms on the method-benchmark plan, then the post hoc report (descriptive).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /path/to/crc_wsi_repr
python idea-stage/review_r1.py readout > idea-stage/REVIEW_R1_READOUT.txt 2>&1; echo "readout exit $?"
python idea-stage/review_r1.py report > idea-stage/REVIEW_R1_REPORT.txt 2>&1; echo "report exit $?"
