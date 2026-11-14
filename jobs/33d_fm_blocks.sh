#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_fmb
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fmb.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fmb.err
# Block means, feature check and shuffled-label checks for FM_BENCHMARK_PROTOCOL.md. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python idea-stage/fm_extract.py check > idea-stage/FM_CHECK.txt 2>&1; echo "check exit $?"
for enc in uni_v2 conch_v1 conch_v15 virchow2 gigapath; do
  : > idea-stage/FM_BLOCKS_$enc.txt
  for c in tcga sr386 cptac; do python idea-stage/fm_benchmark.py blocks $enc $c >> idea-stage/FM_BLOCKS_$enc.txt 2>&1; echo "$enc $c exit $?"; done
  python idea-stage/fm_benchmark.py qc $enc > idea-stage/FM_QC_$enc.txt 2>&1; echo "$enc qc exit $?"
done
