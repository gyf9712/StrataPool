#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=32000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_fig1
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fig1.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fig1.err
# Fig. 1 assets from one public TCGA slide (Prov-GigaPath tissue classifier).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python paper/figures/fig1_assets.py > results/figures_fig1_assets.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
