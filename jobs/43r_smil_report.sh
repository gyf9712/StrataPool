#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_smrp
#BSUB -o /path/to/crc_wsi_repr/logs/%J.smrp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.smrp.err
# SUPERVISED_MIL_PROTOCOL.md analysis.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/supervised_mil.py report > idea-stage/SMIL_REPORT.txt 2>&1; echo "exit $?"
