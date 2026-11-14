#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_bcss_cmp
#BSUB -o /path/to/crc_wsi_repr/logs/%J.crc_bcss_cmp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.crc_bcss_cmp.err
# Breast tissue classifier from BCSS (STRUCTURED_READOUT_PROTOCOL.md, part F). Summaries only.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /path/to/crc_wsi_repr
python idea-stage/bcss_head.py compare > idea-stage/BCSS_COMPARE.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
