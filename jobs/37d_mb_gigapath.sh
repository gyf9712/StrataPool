#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_mbg
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbg.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbg.err
# METHOD_BENCHMARK_PROTOCOL.md: Prov-GigaPath slide embeddings. No result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for c in tcga sr386 cptac; do python idea-stage/method_benchmark.py slide gigapath $c >> idea-stage/MB_SLIDE_gigapath.txt 2>&1; echo "gigapath $c exit $?"; done
