#!/bin/bash
#BSUB -q compbio
#BSUB -n 16
#BSUB -R "rusage[mem=4000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_qc
#BSUB -o /path/to/crc_wsi_repr/logs/%J.qc.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.qc.err
#
# Safe to rerun while SurGen downloads: finished slides are skipped.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/build_targets.py > docs/LABEL_QC.txt 2>&1
tail -3 docs/LABEL_QC.txt
python - <<'PY'
import pandas as pd
from idc_index import IDCClient
c = IDCClient()
c.fetch_index("sm_index")
idc = pd.read_csv("manifests/cptac_coad_idc.tsv", sep="\t")
sm = c.sm_index[c.sm_index.SeriesInstanceUID.isin(idc.SeriesInstanceUID)]
tag = sm.primaryAnatomicStructureModifier_CodeMeaning.map({"Normal": "Normal", "Neoplasm, Primary": "Tumor"}).fillna("unannotated")
pd.DataFrame({"SeriesInstanceUID": sm.SeriesInstanceUID, "tissue": tag}).to_csv("manifests/cptac_tissue_tags.tsv", sep="\t", index=False)
print(tag.value_counts().to_dict())
PY
python scripts/qc_slides.py --workers 14 "$@"
python scripts/qc_summary.py > docs/SLIDE_QC.txt 2>&1
wc -l docs/SLIDE_QC.txt
