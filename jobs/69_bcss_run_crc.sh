#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=32000] span[hosts=1]"
#BSUB -W 8:00
#BSUB -J crc_bcss_crc
#BSUB -o /path/to/crc_wsi_repr/logs/%J.crc_bcss_crc.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.crc_bcss_crc.err
# Breast tissue classifier from BCSS (STRUCTURED_READOUT_PROTOCOL.md, part F). Summaries only.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /path/to/crc_wsi_repr
python idea-stage/bcss_head.py run crc > idea-stage/BCSS_RUN_CRC.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
