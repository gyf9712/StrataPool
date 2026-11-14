#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_cview
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cview.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cview.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/cptac_view.py
