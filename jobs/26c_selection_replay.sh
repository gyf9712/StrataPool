#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_selreplay
#BSUB -o /path/to/crc_wsi_repr/logs/%J.selreplay.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.selreplay.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/selection_repro_replay.py > idea-stage/SELECTION_REPLAY.txt 2>&1
