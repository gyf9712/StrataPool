#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=4000]"
#BSUB -W 0:20
#BSUB -J crc_fig5
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fig5.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fig5.err
# Fig. 5, breast cancer with a breast tissue classifier, from saved summaries.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
cd /path/to/crc_wsi_repr
python paper/figures/fig5_breast.py > results/figures_fig5_breast.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
