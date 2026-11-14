#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_hqc
#BSUB -o /path/to/crc_wsi_repr/logs/%J.hqc.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.hqc.err
# HEAD_QUALITY_PROTOCOL.md pre-run checks: statistics self test, CRC-VAL block metrics, own-set reproduction, agreement, shuffled labels. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/bench_stats.py > idea-stage/HQ_CHECKS.txt 2>&1; echo "selftest exit $?"
python idea-stage/head_quality.py valblocks >> idea-stage/HQ_CHECKS.txt 2>&1; echo "valblocks exit $?"
python idea-stage/head_quality.py check >> idea-stage/HQ_CHECKS.txt 2>&1; echo "check exit $?"
python idea-stage/head_quality.py shuffle >> idea-stage/HQ_CHECKS.txt 2>&1; echo "shuffle exit $?"
