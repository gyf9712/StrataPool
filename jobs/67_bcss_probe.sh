#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=8000]"
#BSUB -W 0:30
#BSUB -J crc_bcss_probe
#BSUB -o /path/to/crc_wsi_repr/logs/%J.bcss_probe.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.bcss_probe.err
# BCSS (CC0) metadata probe: clone the public repository, show the metadata files and test one mask link. No scores.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
D=/path/to/crc_wsi_repr/data/raw/bcss
mkdir -p $D
[ -d $D/repo ] || git clone --depth 1 https://github.com/PathologyDataScience/BCSS.git $D/repo
{
echo "== files"; ls -la $D/repo $D/repo/meta
for f in $D/repo/meta/*; do echo "== $f"; head -c 1500 "$f"; echo; wc -l "$f"; done
echo "== mask link test"
python - <<'EOF'
import csv, glob, urllib.request
for f in glob.glob("/path/to/crc_wsi_repr/data/raw/bcss/repo/meta/*.csv"):
    rows = list(csv.DictReader(open(f)))
    if rows and "mask_link" in rows[0]:
        url = rows[0]["mask_link"]
        print("link column in", f, "first link", url[:120])
        try:
            r = urllib.request.urlopen(url, timeout=60)
            print("status", r.status, "type", r.headers.get("Content-Type"), "length", r.headers.get("Content-Length"))
        except Exception as e:
            print("link failed:", repr(e)[:300])
EOF
echo "== tar members for a BCSS slide"
python - <<'EOF'
import tarfile, io, h5py, numpy as np
for t in ("TCGA-BRCA_IDC", "TCGA-BRCA_OTHERS"):
    with tarfile.open(f"/path/to/crc_wsi_repr/data/features/uni2h/TCGA/{t}.tar.gz", "r:gz") as tar:
        n = [m for m in tar.getnames() if m.endswith(".h5")]
        print(t, len(n), n[:3])
EOF
} > /path/to/crc_wsi_repr/idea-stage/BCSS_PROBE.txt 2>&1
echo done
