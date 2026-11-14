#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=32000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_feat_BRCA
#BSUB -o /path/to/crc_wsi_repr/logs/%J.feat_BRCA.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.feat_BRCA.err
# Stratum means, tile counts and class counts for TCGA-BRCA (UNI2-h public features, colorectal tissue classifier), as for HNSC/BLCA.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/confirm_cancer.py features BRCA > results/CROSS_FEATURES_BRCA.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
