#!/usr/bin/env python
"""Check what is on disk against the manifests and write docs/DATA_STATUS.md."""
import csv
import glob
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAGIC = {".svs": (b"II*\x00", b"MM\x00*", b"II+\x00"), ".czi": (b"ZISRAWFILE",)}


def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check_http(name, manifest, outdir):
    rows = read_tsv(os.path.join(ROOT, "manifests", manifest))
    present, gb, bad_size, bad_magic, partial = 0, 0.0, [], [], 0
    for r in rows:
        p = os.path.join(ROOT, outdir, r["rel_path"])
        partial += os.path.exists(p + ".part")
        if not os.path.exists(p):
            continue
        n = os.path.getsize(p)
        present += 1
        gb += n / 1e9
        if r.get("size") and n != int(r["size"]):
            bad_size.append(r["rel_path"])
        magic = MAGIC.get(os.path.splitext(p)[1].lower())
        if magic:
            with open(p, "rb") as f:
                if not f.read(16).startswith(magic):
                    bad_magic.append(r["rel_path"])
    return (name, len(rows), present, f"{gb:.1f}", partial, len(bad_size), len(bad_magic))


def check_cptac():
    path = os.path.join(ROOT, "manifests", "cptac_coad_idc.tsv")
    if not os.path.exists(path):
        return ("CPTAC-COAD (IDC)", 0, 0, "0", 0, 0, 0)
    rows = read_tsv(path)
    present, gb, bad = 0, 0.0, 0
    for r in rows:
        d = os.path.join(ROOT, "data", "raw", "cptac_coad", r["PatientID"], r["SeriesInstanceUID"])
        files = glob.glob(os.path.join(d, "*"))
        if not files:
            continue
        mb = sum(os.path.getsize(f) for f in files) / 1e6
        gb += mb / 1e3
        if mb >= 0.99 * float(r["series_size_MB"]):
            present += 1
        else:
            bad += 1
    return ("CPTAC-COAD (IDC)", len(rows), present, f"{gb:.1f}", bad, 0, 0)


table = [
    check_http("TCGA-COAD/READ diagnostic", "tcga_coadread_dx.tsv", "data/raw/tcga_coadread"),
    check_cptac(),
    check_http("SurGen CZI", "surgen_czi.tsv", "data/raw/surgen"),
    check_http("Labels", "labels.tsv", "data/labels"),
]
lines = [f"# Data status\n\nGenerated {time.strftime('%Y-%m-%d %H:%M %Z')} by scripts/verify_data.py.\n",
         "| Dataset | Expected | Complete | GB on disk | Partial | Size mismatch | Bad magic |",
         "|---|---|---|---|---|---|---|"]
lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in table]
models = os.path.join(ROOT, "models", "MANIFEST.tsv")
if os.path.exists(models):
    lines += ["\n## Models and gated files\n", "| Slot | Repo | Status | Revision |", "|---|---|---|---|"]
    lines += [f"| {r['slot']} | {r['repo']} | {r['status']} | {r['revision'][:10]} |" for r in read_tsv(models)]
text = "\n".join(lines) + "\n"
with open(os.path.join(ROOT, "docs", "DATA_STATUS.md"), "w") as f:
    f.write(text)
print(text)
