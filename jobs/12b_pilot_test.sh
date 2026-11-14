#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_ptest
#BSUB -o /path/to/crc_wsi_repr/logs/%J.ptest.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.ptest.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/pilot_test_patch.py
