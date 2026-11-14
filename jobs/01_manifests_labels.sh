#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 3:00
#BSUB -J crc_manifests
#BSUB -o /path/to/crc_wsi_repr/logs/%J.manifests.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.manifests.err
source /path/to/crc_wsi_repr/jobs/common.sh
set -eo pipefail
activate_env
python scripts/make_manifests.py all
python scripts/download_http.py manifests/labels.tsv data/labels --workers 4
