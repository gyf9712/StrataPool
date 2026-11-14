#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_qcview
#BSUB -o /path/to/crc_wsi_repr/logs/%J.qcview.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.qcview.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/qc_view.py > docs/SLIDE_QC_FLAGS.txt 2>&1
