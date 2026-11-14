#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=2000] span[hosts=1]"
#BSUB -W 240:00
#BSUB -J crc_surgen
#BSUB -o /path/to/crc_wsi_repr/logs/%J.surgen.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.surgen.err
#
# 3.9 TB. CZI only; the OME-Zarr copy of the same slides is 47.5 TB.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/download_http.py manifests/surgen_czi.tsv data/raw/surgen --workers 6
