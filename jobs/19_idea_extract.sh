#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 8
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=12000"
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_ideax
#BSUB -o /path/to/crc_wsi_repr/logs/%J.ideax.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.ideax.err
#
# Ends at the time limit by design: the slide order is an unbiased sample at any prefix.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/idea_extract.py
