#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_smss
#BSUB -o /path/to/crc_wsi_repr/logs/%J.smss.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.smss.err
# SUPERVISED_MIL_PROTOCOL.md check 3 summary (pass band .45-.55).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/supervised_mil.py shufsummary > idea-stage/SMIL_SHUFFLE.txt 2>&1
rc=$?; echo "exit $rc"; exit $rc
