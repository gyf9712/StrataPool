#!/bin/bash
#BSUB -J crc_figplot
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=8000]"
#BSUB -W 1:00
#BSUB -o /path/to/crc_wsi_repr/logs/%J.figplot.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.figplot.err
# Redraw one paper figure from saved summaries: SCRIPT=<name>.py [ARGS=...] bsub < jobs/90_fig_plot.sh
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
cd /path/to/crc_wsi_repr
python paper/figures/$SCRIPT $ARGS > results/figures_plot_${SCRIPT%.py}.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
