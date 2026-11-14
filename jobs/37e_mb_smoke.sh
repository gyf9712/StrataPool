#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_mbs
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbs.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbs.err
# METHOD_BENCHMARK_PROTOCOL.md check 1-2: timing, memory, epochs, training-part AUC. No test AUC.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/method_benchmark.py smoke > idea-stage/MB_SMOKE.txt 2>&1; echo "smoke exit $?"
