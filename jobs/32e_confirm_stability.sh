#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_cons
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cons.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cons.err
# Post hoc description from saved tables for CONFIRM_CANCER_PROTOCOL.md. No model is fitted and no verdict changes.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
for t in confirm_HNSC confirm_BLCA new_LUAD new_BRCA; do python idea-stage/confirm_cancer.py stability $t > idea-stage/CONFIRM_STABILITY_$t.txt 2>&1; echo "$t exit $?"; done
