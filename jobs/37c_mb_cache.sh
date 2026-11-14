#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_mbc[1-10]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbc.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbc.err
# METHOD_BENCHMARK_PROTOCOL.md: fixed tile set and capped block means, one FM and cohort per element. No result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
i=$((LSB_JOBINDEX-1)); enc=$(echo uni_v2 conch_v1 conch_v15 virchow2 gigapath | cut -d' ' -f$((i/2+1))); c=$(echo tcga sr386 | cut -d' ' -f$((i%2+1)))
python idea-stage/method_benchmark.py cache $enc $c > idea-stage/MB_CACHE_${enc}_$c.txt 2>&1; echo "cache $enc $c exit $?"
