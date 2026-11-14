#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 72:00
#BSUB -J crc_fmr[1-5]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.fmr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.fmr.err
# Main analysis of FM_BENCHMARK_PROTOCOL.md, one FM per array element.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
enc=$(echo conch_v1 conch_v15 virchow2 gigapath conch_v1+virchow2 | cut -d' ' -f$LSB_JOBINDEX)
python idea-stage/fm_benchmark.py run $enc > idea-stage/FM_RUN_$enc.txt 2>&1; echo "$enc exit $?"
