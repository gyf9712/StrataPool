#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=4000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_newf
#BSUB -o /path/to/crc_wsi_repr/logs/%J.newf.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.newf.err
# Public UNI2-h features and cBioPortal labels for NEW_CANCER_PROTOCOL.md: LUAD and BRCA. No result is computed.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
set -e
for c in LUAD BRCA; do python idea-stage/new_cancer.py fetch $c > idea-stage/NEW_FETCH_$c.txt 2>&1; done
