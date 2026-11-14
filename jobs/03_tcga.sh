#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=2000] span[hosts=1]"
#BSUB -W 96:00
#BSUB -J crc_tcga
#BSUB -o /path/to/crc_wsi_repr/logs/%J.tcga.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.tcga.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/download_http.py manifests/tcga_coadread_dx.tsv data/raw/tcga_coadread --workers 8
