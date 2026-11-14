#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_preport
#BSUB -o /path/to/crc_wsi_repr/logs/%J.preport.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.preport.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/pilot_report.py > docs/PILOT_REPORT.txt 2>&1
