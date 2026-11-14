#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 48:00
#BSUB -J crc_hqr
#BSUB -o /path/to/crc_wsi_repr/logs/%J.hqr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.hqr.err
# HEAD_QUALITY_PROTOCOL.md main run and report, after the checks passed and the code hashes were recorded.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/head_quality.py run > idea-stage/HQ_RUN.txt 2>&1; echo "run exit $?"
python idea-stage/head_quality.py report > idea-stage/HQ_REPORT.txt 2>&1; echo "report exit $?"
