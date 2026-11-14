#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_blackr
#BSUB -o /path/to/crc_wsi_repr/logs/%J.blackr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.blackr.err
# Report the full-resolution masks, then rebuild SR386 means without those tiles and repeat the label-shuffle check.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
python idea-stage/external_black_mask.py summary > idea-stage/EXTERNAL_BLACK_MASK.txt 2>&1
EXT_COHORTS=sr386 python idea-stage/external_compartments.py > idea-stage/EXTERNAL_QC.txt 2>&1
EXT_QC_ONLY=1 python idea-stage/external_validation.py >> idea-stage/EXTERNAL_QC.txt 2>&1
