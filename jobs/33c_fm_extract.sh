#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 47:00
#BSUB -J crc_fme[1-6]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.fme.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.fme.err
# Tile features for every FM, for FM_BENCHMARK_PROTOCOL.md. Finished slides are skipped on a rerun. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/fm_extract.py extract --shard $((LSB_JOBINDEX-1)) --shards 6
