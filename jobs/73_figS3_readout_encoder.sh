#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=4000]"
#BSUB -W 0:20
#BSUB -J crc_figS3
#BSUB -o /path/to/crc_wsi_repr/logs/%J.figS3.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.figS3.err
# Supp. Fig. S3, readout against encoder, redrawn from saved CSVs.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
cd /path/to/crc_wsi_repr
python paper/figures/readout_vs_encoder.py fig > results/figures_readout_encoder_fig.log 2>&1; rc=$?; echo "exit $rc"; exit $rc
