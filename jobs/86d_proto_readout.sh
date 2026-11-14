#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=90000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_pread
#BSUB -o /path/to/crc_wsi_repr/logs/%J.proto_readout.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.proto_readout.err
# PROTOTYPE_MAIN_PROTOCOL.md: scores of all arms on the saved benchmark plan.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/prototype_main.py readout > idea-stage/PROTO_READOUT.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
