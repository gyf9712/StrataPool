#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_extco
#BSUB -o /path/to/crc_wsi_repr/logs/%J.extco.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.extco.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/external_compartments.py > idea-stage/EXTERNAL_QC.txt 2>&1
EXT_QC_ONLY=1 python idea-stage/external_validation.py >> idea-stage/EXTERNAL_QC.txt 2>&1
