#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_newv
#BSUB -o /path/to/crc_wsi_repr/logs/%J.newv.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.newv.err
# Verdict from the saved tables of 31d, which crashed in verdict() after saving them. Fits nothing.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
for c in LUAD BRCA; do python idea-stage/new_cancer.py reverdict $c > idea-stage/NEW_VERDICT_$c.txt 2>&1; echo "$c exit $?"; done
