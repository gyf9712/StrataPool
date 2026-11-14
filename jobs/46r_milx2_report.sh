#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_mx2r
#BSUB -o /path/to/crc_wsi_repr/logs/%J.mx2r.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.mx2r.err
# MIL_REPEATS_ADDENDUM.md step 2 analysis.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/mil_ext2.py report > idea-stage/MILX2_REPORT.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
