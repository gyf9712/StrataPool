#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_pspatial
#BSUB -o /path/to/crc_wsi_repr/logs/%J.pspatial.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.pspatial.err
#
# Needs results/pilot/gate from 15_pilot_gate.sh and results/tissue/head.npz from 17_tissue_head.sh.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/build_spatial.py > docs/PILOT_SPATIAL.txt 2>&1
