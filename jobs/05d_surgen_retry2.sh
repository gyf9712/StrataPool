#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=2000] span[hosts=1]"
#BSUB -W 72:00
#BSUB -J crc_srretry
#BSUB -o /path/to/crc_wsi_repr/logs/%J.srretry.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.srretry.err
# SR386 files the main download reported as failed. Sized manifest, so a short file cannot pass; resumes from .part.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python scripts/download_http.py manifests/surgen_sr386_retry2.tsv data/raw/surgen --workers 1
