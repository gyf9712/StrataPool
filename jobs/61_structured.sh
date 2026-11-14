#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 8:00
#BSUB -J crc_structured
#BSUB -o /path/to/crc_wsi_repr/logs/%J.structured.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.structured.err
# Composition mechanism and unified readout (STRUCTURED_READOUT_PROTOCOL.md, part A). Summaries only.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/structured.py fit > idea-stage/STRUCTURED_FIT.txt 2>&1; rc=$?; echo "fit exit $rc"
[ $rc -eq 0 ] && python idea-stage/structured.py report > idea-stage/STRUCTURED_REPORT.txt 2>&1; echo "report exit $?"
