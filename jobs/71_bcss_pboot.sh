#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=32000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_bcss_pboot
#BSUB -o /path/to/crc_wsi_repr/logs/%J.bcss_pboot.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.bcss_pboot.err
# Patient-level resampling for the breast readouts (STRUCTURED_READOUT_PROTOCOL.md, part F, post hoc addition). Summaries only.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /path/to/crc_wsi_repr
python idea-stage/bcss_head.py pboot > idea-stage/BCSS_PBOOT.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
