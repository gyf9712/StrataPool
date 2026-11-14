#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=4000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_models
#BSUB -o /path/to/crc_wsi_repr/logs/%J.models.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.models.err
#
# Safe to rerun: cached snapshots are reused. Rerun after each gated repo is approved.
source /path/to/crc_wsi_repr/jobs/common.sh
set -eo pipefail
activate_env
python scripts/fetch_hf.py
if [ -f data/annotations/histgen/annotation712_update.json ] && [ -f manifests/tcga_coadread_dx.meta.tsv ]; then
    python scripts/histgen_filter.py
fi
cat models/MANIFEST.tsv
