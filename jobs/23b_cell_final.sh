#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_cellcmp
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cellcmp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cellcmp.err
#
# Needs jobs/23a_cell_features.sh. Submit after the CONCH extraction has ended; slides not extracted count as missing.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/cell_vs_embedding.py > idea-stage/CELL_VS_EMBEDDING_FINAL.txt 2>&1
