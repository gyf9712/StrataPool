#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_black
#BSUB -o /path/to/crc_wsi_repr/logs/%J.black.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.black.err
# Share of unscanned black pixels in extracted tiles, per predicted class. No labels read.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/external_black_check.py 2>&1 | tee idea-stage/EXTERNAL_BLACK.txt
