#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_mbt
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbt.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbt.err
# METHOD_BENCHMARK_PROTOCOL.md: TITAN slide embeddings. No result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for c in tcga sr386 cptac; do python idea-stage/method_benchmark.py slide titan $c >> idea-stage/MB_SLIDE_titan.txt 2>&1; echo "titan $c exit $?"; done
