#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=12000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 47:00
#BSUB -J crc_ext386[1-2]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.ext386.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.ext386.err
# Rerun after the SR386 download ends: finished slides are skipped.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/external_extract.py --cohort sr386 --shard $((LSB_JOBINDEX-1)) --shards 2
