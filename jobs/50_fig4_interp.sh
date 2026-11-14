#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=48000] span[hosts=1]"
#BSUB -W 2:00
#BSUB -J crc_f4i
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fig4_interp_data.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fig4_interp_data.err
# Paper figure data: fig4_interp_data (summaries only).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python paper/figures/fig4_interp_data.py > results/figures_fig4_interp_data.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
