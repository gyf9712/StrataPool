#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=32000] span[hosts=1]"
#BSUB -W 8:00
#BSUB -J crc_cross_BLCA
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cross_BLCA.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cross_BLCA.err
# Tissue-structured readouts on TCGA-BLCA (STRUCTURED_READOUT_PROTOCOL.md, part B). Summaries only.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/cross_cancer.py run BLCA > idea-stage/CROSS_RUN_BLCA.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
