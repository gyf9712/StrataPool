#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_cp2d
#BSUB -o /path/to/crc_wsi_repr/logs/%J.readout2.comp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.readout2.comp.err
# COMPOSITION_PROTOCOL.md amendment 1: readout2.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/composition.py readout2 > idea-stage/COMP2_READOUT.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
