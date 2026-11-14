#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=24000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_mb5[1-3]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mb5.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mb5.err
# METHOD_BENCHMARK_PROTOCOL.md: CONCH v1.5 block means on the 512 px grid. No result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
c=$(echo tcga sr386 cptac | cut -d' ' -f$LSB_JOBINDEX); python idea-stage/method_benchmark.py blocks512 $c > idea-stage/MB_BLOCKS512_$c.txt 2>&1; echo "blocks512 $c exit $?"
