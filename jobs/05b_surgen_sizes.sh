#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=2000]"
#BSUB -W 4:00
#BSUB -J crc_ssize
#BSUB -o /path/to/crc_wsi_repr/logs/%J.ssize.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.ssize.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/surgen_sizes.py > docs/SURGEN_SIZES.txt 2>&1
