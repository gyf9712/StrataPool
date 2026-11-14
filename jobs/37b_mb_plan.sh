#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_mbp
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbp.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbp.err
# METHOD_BENCHMARK_PROTOCOL.md: self tests and the draw plan. No result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python idea-stage/bench_stats.py > idea-stage/MB_PREP.txt 2>&1; echo "stats selftest exit $?"
python idea-stage/mil_models.py >> idea-stage/MB_PREP.txt 2>&1; echo "models selftest exit $?"
python idea-stage/method_benchmark.py plan >> idea-stage/MB_PREP.txt 2>&1; echo "plan exit $?"
