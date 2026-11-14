#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=4000]"
#BSUB -W 0:20
#BSUB -J crc_fig6
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fig6.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fig6.err
# Fig. 6, RNA-guided representations, from saved summaries.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
cd /path/to/crc_wsi_repr
python paper/figures/fig6_rna.py > results/figures_fig6_rna.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
