#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_rv2
#BSUB -o /path/to/crc_wsi_repr/logs/%J.rv2.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.rv2.err
# Re-review: ridge scores for ten nulls, capped E_comp and 12 extra n = 50 repeats, then the post hoc report (descriptive).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /path/to/crc_wsi_repr
python idea-stage/review_r2.py readout > idea-stage/REVIEW_R2_READOUT.txt 2>&1; echo "readout exit $?"
python idea-stage/review_r2.py report > idea-stage/REVIEW_R2_REPORT.txt 2>&1; echo "report exit $?"
