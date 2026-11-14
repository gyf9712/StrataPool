#!/usr/bin/env python
"""Write manifests/tcga_reports.tsv: the open-access GDC pathology report PDFs for TCGA-COAD/READ.

These are the originals behind the cleaned HistGen text, kept to audit that text.
"""
import csv
import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GDC = "https://api.gdc.cancer.gov"

filters = {"op": "and", "content": [
    {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-COAD", "TCGA-READ"]}},
    {"op": "in", "content": {"field": "data_type", "value": ["Pathology Report"]}},
    {"op": "in", "content": {"field": "access", "value": ["open"]}}]}
body = json.dumps({"filters": filters, "size": 2000, "fields": "file_id,file_name,file_size,md5sum,cases.submitter_id,cases.project.project_id"}).encode()
req = urllib.request.Request(f"{GDC}/files", body, {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as f:
    hits = json.load(f)["data"]["hits"]

rows, meta = [], []
for h in hits:
    rows.append(dict(url=f"{GDC}/data/{h['file_id']}", rel_path=h["file_name"], size=h["file_size"], md5=h["md5sum"]))
    meta.append(dict(file_name=h["file_name"], case=h["cases"][0]["submitter_id"], project=h["cases"][0]["project"]["project_id"], n_cases=len(h["cases"])))
for name, table in (("tcga_reports.tsv", rows), ("tcga_reports.meta.tsv", meta)):
    with open(os.path.join(ROOT, "manifests", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]), delimiter="\t")
        w.writeheader()
        w.writerows(table)
print(f"GDC pathology reports: {len(rows)} files, {len({m['case'] for m in meta})} cases, {sum(r['size'] for r in rows) / 1e6:.0f} MB")
