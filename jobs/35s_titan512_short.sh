#!/bin/bash
#BSUB -q gpu_short
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=12000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 0:30
#BSUB -J crc_t5s[1-120]%4
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.t5s.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.t5s.err
# CONCH v1.5 on the 512 px, 20x grid for TITAN (METHOD_BENCHMARK_PROTOCOL.md). Shared claim-based worker. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/fm_extract.py work --encs conch_v15 --px 512 --grid hest_physical_512 --max-minutes 20 --short; echo "worker exit $?"
