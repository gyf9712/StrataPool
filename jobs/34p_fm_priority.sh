#!/bin/bash
#BSUB -q gpu_priority
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 72:00
#BSUB -J crc_fmp[1-8]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.fmp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.fmp.err
# Shared tile feature worker for FM_BENCHMARK_PROTOCOL.md. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/fm_extract.py work --max-minutes 4200
echo "worker exit $?"
