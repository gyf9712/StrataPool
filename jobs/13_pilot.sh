#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 8
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_pilot
#BSUB -o /path/to/crc_wsi_repr/logs/%J.pilot.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.pilot.err
#
# Safe to rerun: finished outputs are skipped. flash-attn is not needed here; run on any A100/H100.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/pilot_extract.py "$@"
