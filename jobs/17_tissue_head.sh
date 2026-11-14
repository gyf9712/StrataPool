#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 8
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=8000"
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 8:00
#BSUB -J crc_tissue
#BSUB -o /path/to/crc_wsi_repr/logs/%J.tissue.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.tissue.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/tissue_classifier.py > docs/TISSUE_HEAD.txt 2>&1
