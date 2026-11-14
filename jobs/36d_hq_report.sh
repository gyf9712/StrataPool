#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_hqp
#BSUB -o /path/to/crc_wsi_repr/logs/%J.hqp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.hqp.err
# HEAD_QUALITY_PROTOCOL.md: report rerun after the NaN-skipping bootstrap fix (change log).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/bench_stats.py > idea-stage/HQ_REPORT.txt 2>&1; echo "selftest exit $?"
python idea-stage/head_quality.py report >> idea-stage/HQ_REPORT.txt 2>&1; echo "report exit $?"
