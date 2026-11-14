#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_mbu
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbu.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbu.err
# METHOD_BENCHMARK_PROTOCOL.md check 3: MIL with shuffled labels on UNI2-h (dry run).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/method_benchmark.py work --shuffle --max-minutes 1400 > idea-stage/MB_SHUFFLE_MIL.txt 2>&1; echo "shuffle exit $?"
