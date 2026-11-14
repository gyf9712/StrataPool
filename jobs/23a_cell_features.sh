#!/bin/bash
#BSUB -q compbio
#BSUB -n 16
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_cellf
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cellf.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cellf.err
#
# Safe to rerun: finished downloads are skipped.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python idea-stage/cell_prep.py fetch
python idea-stage/cell_features.py > idea-stage/CELL_FEATURES.txt 2>&1
