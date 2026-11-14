#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_qcctl
#BSUB -o /path/to/crc_wsi_repr/logs/%J.qcctl.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.qcctl.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/build_targets.py > docs/LABEL_QC.txt 2>&1
python scripts/qc_nuclei_control.py > docs/NUCLEI_CONTROL.txt 2>&1
