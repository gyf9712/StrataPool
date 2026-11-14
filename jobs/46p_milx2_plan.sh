#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_mx2p
#BSUB -o /path/to/crc_wsi_repr/logs/%J.mx2p.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.mx2p.err
# MIL_REPEATS_ADDENDUM.md step 2: plan repeats 22-29 and ridge scores on them.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/mil_ext2.py plan > idea-stage/MILX2_PLAN.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
