#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_verify
#BSUB -o /path/to/crc_wsi_repr/logs/%J.verify.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.verify.err
#
# Safe at any time, including while downloads run: reports what is complete so far.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/verify_data.py
python scripts/probe_slides.py 3
