#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=8000]"
#BSUB -W 0:30
#BSUB -J crc_cw
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cw.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cw.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/cptac_crosswalk.py > docs/CPTAC_CROSSWALK.txt 2>&1
