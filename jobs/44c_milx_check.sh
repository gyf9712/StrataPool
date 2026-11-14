#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_mxck
#BSUB -o /path/to/crc_wsi_repr/logs/%J.mxck.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.mxck.err
# MIL_REPEATS_ADDENDUM.md: plan checks before any extra-repeat MIL score.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/mil_ext.py check > idea-stage/MILX_CHECK.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
