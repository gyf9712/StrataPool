#!/bin/bash
#BSUB -q gpu_short
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=12000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_fms2[1-300]%18
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.fms2.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.fms2.err
# Short shared worker for FM_BENCHMARK_PROTOCOL.md: one encoder per job, so it loads fast. Stops taking work well before the 30 minute limit. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
i=$(( (LSB_JOBINDEX-1) % 4 + 1 ))
enc=$(echo conch_v1 conch_v15 virchow2 gigapath | cut -d' ' -f$i)
python idea-stage/fm_extract.py work --encs $enc --max-minutes 20 --short
echo "worker $enc exit $?"
