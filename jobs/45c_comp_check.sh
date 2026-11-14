#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_cpck
#BSUB -o /path/to/crc_wsi_repr/logs/%J.check.comp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.check.comp.err
# COMPOSITION_PROTOCOL.md: check.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python idea-stage/composition.py check > idea-stage/COMP_CHECK.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
