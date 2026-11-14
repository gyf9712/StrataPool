#!/bin/bash
#BSUB -q gpu_short
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_gps[1-3]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.gps.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.gps.err
# Post-hoc GigaPath slide sensitivity (METHOD_BENCHMARK_PROTOCOL.md change log 2026-11-11). 1: c20, 2: lv0, 3: bf16 check on TCGA.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
case $LSB_JOBINDEX in
  1) for c in tcga sr386 cptac; do python idea-stage/gigapath_sens.py extract c20 $c >> idea-stage/MB_GSENS_c20.txt 2>&1; echo "c20 $c exit $?"; done ;;
  2) for c in tcga sr386 cptac; do python idea-stage/gigapath_sens.py extract lv0 $c >> idea-stage/MB_GSENS_lv0.txt 2>&1; echo "lv0 $c exit $?"; done ;;
  3) python idea-stage/gigapath_sens.py bf16 tcga > idea-stage/MB_GSENS_bf16.txt 2>&1; echo "bf16 exit $?" ;;
esac
