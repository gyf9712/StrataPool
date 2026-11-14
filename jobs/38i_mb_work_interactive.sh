#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 4
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=40000"
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 47:00
#BSUB -J crc_mwi
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mwi.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mwi.err
# METHOD_BENCHMARK_PROTOCOL.md main MIL run, claim-based worker; after the checks passed and the code hashes were recorded.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/method_benchmark.py work --max-minutes 2760
rc=$?
echo "worker exit $rc"
if [ $rc -eq 3 ]; then bsub < /path/to/crc_wsi_repr/jobs/38i_mb_work_interactive.sh; fi
