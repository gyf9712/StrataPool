#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=12000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_extcp
#BSUB -o /path/to/crc_wsi_repr/logs/%J.extcp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.extcp.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/external_extract.py --cohort cptac --shard 0 --shards 1
