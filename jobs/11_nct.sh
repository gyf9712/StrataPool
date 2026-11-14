#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=2000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_nct
#BSUB -o /path/to/crc_wsi_repr/logs/%J.nct.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.nct.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
set -e
python scripts/download_http.py manifests/nct_crc.tsv data/raw/nct_crc --workers 2
cd data/raw/nct_crc
for z in *.zip; do unzip -q -n "$z"; done
ls
find . -name "*.tif" | wc -l
