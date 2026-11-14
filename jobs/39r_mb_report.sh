#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_mbP
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbP.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbP.err
# METHOD_BENCHMARK_PROTOCOL.md pre-registered report (P1, P2, descriptive), run once after all 60 MIL units finished.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
md5sum idea-stage/method_benchmark.py idea-stage/mil_models.py idea-stage/bench_stats.py
python idea-stage/method_benchmark.py report > idea-stage/MB_REPORT.txt 2>&1; echo "report exit $?"
