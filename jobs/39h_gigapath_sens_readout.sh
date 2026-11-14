#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_gsr
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.gsr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.gsr.err
# Post-hoc GigaPath slide sensitivity readout (descriptive).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/gigapath_sens.py readout > idea-stage/MB_GSENS_READOUT.txt 2>&1; echo "readout exit $?"
