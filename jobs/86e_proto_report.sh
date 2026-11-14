#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_prep
#BSUB -o /path/to/crc_wsi_repr/logs/%J.proto_report.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.proto_report.err
# PROTOTYPE_MAIN_PROTOCOL.md: primary and secondary families.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/prototype_main.py report > idea-stage/PROTOTYPE_MAIN_RESULTS.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
