#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=16000] span[hosts=1]"
#BSUB -W 1:00
#BSUB -J crc_purity
#BSUB -o /path/to/crc_wsi_repr/logs/%J.purity.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.purity.err
# Tissue classifier against a mutation-based purity proxy (STRUCTURED_READOUT_PROTOCOL.md, part E). Summaries only.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
cd /path/to/crc_wsi_repr
python idea-stage/classifier_purity.py > idea-stage/PURITY_CHECK.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
