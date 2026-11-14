#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 48:00
#BSUB -J crc_select
#BSUB -o /path/to/crc_wsi_repr/logs/%J.select.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.select.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
if [ -n "$SEL_QC_ONLY" ]; then
  python idea-stage/compartment_selection.py > idea-stage/SELECTION_QC.txt 2>&1
else
  python idea-stage/compartment_selection.py > idea-stage/SELECTION.txt 2>&1
fi
