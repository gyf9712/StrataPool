#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 8
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=7000] span[hosts=1]"
#BSUB -W 47:00
#BSUB -J crc_fmi
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fmi.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fmi.err
# Shared tile feature worker for FM_BENCHMARK_PROTOCOL.md. Resubmits itself while work is left, so gpu_interactive keeps running. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/fm_extract.py work --max-minutes 2760
rc=$?
echo "worker exit $rc"
if [ $rc -eq 3 ]; then bsub < /path/to/crc_wsi_repr/jobs/34i_fm_interactive.sh; fi
