#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_pgate
#BSUB -o /path/to/crc_wsi_repr/logs/%J.pgate.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.pgate.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/pilot_gate.py > docs/PILOT_GATE.txt 2>&1
