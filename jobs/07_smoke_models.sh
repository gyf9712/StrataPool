#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=20000"
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_smoke
#BSUB -o /path/to/crc_wsi_repr/logs/%J.smoke.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.smoke.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/smoke_models.py
