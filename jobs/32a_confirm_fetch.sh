#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=4000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_conf
#BSUB -o /path/to/crc_wsi_repr/logs/%J.conf.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.conf.err
# Public UNI2-h features and cBioPortal labels for CONFIRM_CANCER_PROTOCOL.md: HNSC and BLCA. No result is computed.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
set -e
for c in HNSC BLCA; do python idea-stage/confirm_cancer.py fetch $c > idea-stage/CONFIRM_FETCH_$c.txt 2>&1; done
