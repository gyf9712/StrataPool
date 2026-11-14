#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_comppost
#BSUB -o /path/to/crc_wsi_repr/logs/%J.comppost.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.comppost.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/compartment_posthoc.py > idea-stage/COMPARTMENT_POSTHOC.txt 2>&1
