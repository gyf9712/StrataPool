#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=10000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_tilec
#BSUB -o /path/to/crc_wsi_repr/logs/%J.tilec.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.tilec.err
# Source scorers and per-block tile subsets for TILE_SELECTION_PROTOCOL.md, then the label-blind pre-run checks. No arm is compared here.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
python idea-stage/tile_selection.py cache > idea-stage/TILE_SELECTION_CACHE.txt 2>&1
python idea-stage/tile_selection.py qc > idea-stage/TILE_SELECTION_QC.txt 2>&1
