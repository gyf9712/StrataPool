#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 48:00
#BSUB -J crc_extva
#BSUB -o /path/to/crc_wsi_repr/logs/%J.extva.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.extva.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/external_validation.py > idea-stage/EXTERNAL.txt 2>&1
EXT_RAW=1 python idea-stage/external_validation.py > idea-stage/EXTERNAL_RAW.txt 2>&1
