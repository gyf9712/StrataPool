#!/usr/bin/env python
"""Download CPTAC-COAD slide-microscopy series from IDC, skipping series already complete."""
import os
import sys

import pandas as pd
from idc_index import IDCClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "cptac_coad")


def dir_mb(path):
    return sum(os.path.getsize(os.path.join(d, n)) for d, _, ns in os.walk(path) for n in ns) / 1e6


df = pd.read_csv(os.path.join(ROOT, "manifests", "cptac_coad_idc.tsv"), sep="\t")
os.makedirs(OUT, exist_ok=True)
c = IDCClient()
failed = []
for i, r in enumerate(df.itertuples(), 1):
    target = os.path.join(OUT, r.PatientID, r.SeriesInstanceUID)
    if os.path.isdir(target) and dir_mb(target) >= 0.99 * r.series_size_MB:
        print(f"[{i}/{len(df)}] skip {r.SeriesInstanceUID}", flush=True)
        continue
    try:
        c.download_from_selection(downloadDir=OUT, seriesInstanceUID=[r.SeriesInstanceUID],
                                  dirTemplate="%PatientID/%SeriesInstanceUID", show_progress_bar=False)
        ok = os.path.isdir(target) and dir_mb(target) >= 0.99 * r.series_size_MB
    except Exception as e:
        print("error", repr(e), flush=True)
        ok = False
    print(f"[{i}/{len(df)}] {'ok' if ok else 'FAILED'} {r.SeriesInstanceUID} {r.series_size_MB:.0f}MB", flush=True)
    if not ok:
        failed.append(r.SeriesInstanceUID)
print("SUMMARY cptac failed:", len(failed), "of", len(df), flush=True)
sys.exit(3 if failed else 0)
