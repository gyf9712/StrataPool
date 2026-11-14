#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=4000] span[hosts=1]"
#BSUB -W 72:00
#BSUB -J crc_tilecpu
#BSUB -o /path/to/crc_wsi_repr/logs/%J.tilecpu.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.tilecpu.err
# CPU arms of TILE_SELECTION_PROTOCOL.md and the verdict. Submit after 29b so the summary merges the GPU rows.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
python idea-stage/tile_selection.py > idea-stage/TILE_SELECTION.txt 2>&1
