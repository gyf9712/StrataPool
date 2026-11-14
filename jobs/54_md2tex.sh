#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=2000]"
#BSUB -W 0:10
#BSUB -J crc_md2tex
#BSUB -o /path/to/crc_wsi_repr/logs/%J.md2tex.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.md2tex.err
# Convert paper/sections/*.md to LaTeX fragments in paper/latex/sections/ (text only).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python paper/latex/md2tex.py > results/md2tex.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
