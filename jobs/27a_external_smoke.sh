#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=12000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_extsm
#BSUB -o /path/to/crc_wsi_repr/logs/%J.extsm.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.extsm.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export EXT_ONLY_PILOT=1
python idea-stage/external_extract.py --cohort sr386
python idea-stage/external_extract.py --cohort cptac
python idea-stage/external_check.py > idea-stage/EXTERNAL_SMOKE.txt 2>&1
