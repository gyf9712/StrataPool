#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=60000] span[hosts=1]"
#BSUB -W 3:00
#BSUB -J crc_fig23
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fig23.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fig23.err
# Summary numbers for Fig. 2, Fig. 3 and the Results text.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python paper/figures/fig23_data.py > results/figures_fig23_data.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
