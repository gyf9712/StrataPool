#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_mm
#BSUB -o /path/to/crc_wsi_repr/logs/%J.mm.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.mm.err
#
# Safe to rerun, including while SurGen downloads; finished reports are skipped.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4
python scripts/fetch_gdc_reports.py
python scripts/download_http.py manifests/tcga_reports.tsv data/annotations/gdc_reports --workers 4
python scripts/download_http.py manifests/tcga_reports_text.tsv data/annotations/tcga_reports --workers 1
python scripts/build_multimodal.py > docs/MULTIMODAL_QC.txt 2>&1
