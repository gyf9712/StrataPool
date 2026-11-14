#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_selhead
#BSUB -o /path/to/crc_wsi_repr/logs/%J.selhead.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.selhead.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/compartment_headroom.py > idea-stage/SELECTION_HEADROOM.txt 2>&1
