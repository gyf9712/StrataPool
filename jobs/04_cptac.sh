#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=2000] span[hosts=1]"
#BSUB -W 48:00
#BSUB -J crc_cptac
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cptac.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cptac.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/fetch_cptac_idc.py
