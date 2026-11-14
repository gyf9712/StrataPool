#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_f2b
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fig2_bench_data.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fig2_bench_data.err
# Paper figure data: fig2_bench_data (summaries only).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python paper/figures/fig2_bench_data.py > results/figures_fig2_bench_data.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
