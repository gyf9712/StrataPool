#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -o /path/to/crc_wsi_repr/logs/%J.rv2t.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.rv2t.err
# Re-review: one pass over native tiles for head confidence, cross-FM agreement and ten shuffled-partition nulls. COHORT from the env.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /path/to/crc_wsi_repr
python idea-stage/review_r2.py tiles $COHORT > idea-stage/REVIEW_R2_TILES_$COHORT.txt 2>&1; echo "tiles exit $?"
