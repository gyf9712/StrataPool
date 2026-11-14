#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 8:00
#BSUB -J crc_pprep
#BSUB -o /path/to/crc_wsi_repr/logs/%J.pprep.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.pprep.err
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
set -e
python scripts/apply_trident_patch.py
python scripts/pilot_select.py
python scripts/download_http.py manifests/pilot_sr1482.tsv data/raw/surgen --workers 3
python scripts/qc_slides.py --workers 3
python scripts/qc_summary.py > docs/SLIDE_QC.txt 2>&1
python scripts/pilot_test_patch.py
