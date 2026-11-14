#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 47:00
#BSUB -J crc_tileg
#BSUB -o /path/to/crc_wsi_repr/logs/%J.tileg.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.tileg.err
# T_tau and ABMIL for TILE_SELECTION_PROTOCOL.md. TILE_MODE=smoke times four draws and prints no AUC; the full run waits for external validation.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "${TILE_MODE:-run}" = smoke ]; then
  python idea-stage/tile_gpu.py smoke > idea-stage/TILE_GPU_SMOKE.txt 2>&1
else
  python idea-stage/tile_gpu.py > idea-stage/TILE_GPU.txt 2>&1
fi
