#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_conq
#BSUB -o /path/to/crc_wsi_repr/logs/%J.conq.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.conq.err
# Block means, task counts and shuffled-label checks for CONFIRM_CANCER_PROTOCOL.md. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for c in HNSC BLCA; do
  python idea-stage/confirm_cancer.py features $c > idea-stage/CONFIRM_FEATURES_$c.txt 2>&1; echo "$c features exit $?"
  python idea-stage/confirm_cancer.py qc $c > idea-stage/CONFIRM_QC_$c.txt 2>&1; echo "$c qc exit $?"
done
