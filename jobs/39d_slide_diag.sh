#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_sdg
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.sdg.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.sdg.err
# Label-free slide-embedding diagnostics after MB_REPORT (S_gigapath near chance).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python idea-stage/slide_diag.py > idea-stage/MB_SLIDE_DIAG.txt 2>&1; echo "diag exit $?"
