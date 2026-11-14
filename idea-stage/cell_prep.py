#!/usr/bin/env python
"""Prepare the cell-versus-embedding comparison on a compute node.

means: mean-pools UNI2-h public features for COAD and READ without unpacking the tars, to data/features/uni2h/means.npz.
fetch: downloads public HoVer-Net h5ad files for the catalog in idea-stage/catalog/crc_hovernet_h5ad.tsv.
inspect: prints the structure of the first few h5ad files.
"""
import csv
import gzip
import io
import os
import shutil
import sys
import tarfile
import urllib.request

import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNI = os.path.join(ROOT, "data/features/uni2h")
CELL = os.path.join(ROOT, "data/features/hovernet")
BASE = "https://store.cancerdatasci.org/"


def means():
    names, vecs, counts = [], [], []
    for project in ("TCGA-READ", "TCGA-COAD"):
        with tarfile.open(os.path.join(UNI, "TCGA", f"{project}.tar.gz"), "r:gz") as tar:
            for m in tar:
                if not m.name.endswith(".h5"):
                    continue
                with h5py.File(io.BytesIO(tar.extractfile(m).read()), "r") as f:
                    x = np.squeeze(f["features"][:])
                names.append(os.path.basename(m.name)[:-3])
                vecs.append(x.mean(0))
                counts.append(len(x))
                if len(names) % 100 == 0:
                    print(project, len(names), flush=True)
    np.savez(os.path.join(UNI, "means.npz"), names=np.array(names), X=np.array(vecs, np.float32), tiles=np.array(counts))
    print("saved", len(names), np.array(vecs).shape, "median tiles", np.median(counts))


def fetch(limit=0):
    with open(os.path.join(ROOT, "idea-stage/catalog/crc_hovernet_h5ad.tsv"), newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    os.makedirs(CELL, exist_ok=True)
    ok = bad = 0
    for r in rows[:limit or None]:
        dest = os.path.join(CELL, os.path.basename(r["fullpath"]))
        req = urllib.request.Request(BASE + r["fullpath"], headers={"User-Agent": "crc-wsi-repr/1.0"})
        if os.path.exists(dest):
            ok += 1
            continue
        try:
            with urllib.request.urlopen(req, timeout=300) as resp, open(dest + ".part", "wb") as out:
                want = int(resp.headers.get("Content-Length") or -1)
                shutil.copyfileobj(resp, out, 1 << 20)
            got = os.path.getsize(dest + ".part")
            if want not in (-1, got):
                raise IOError(f"short transfer {got} of {want}")
            os.replace(dest + ".part", dest)
            ok += 1
        except Exception as e:
            bad += 1
            print("failed", r["fullpath"], repr(e)[:120], flush=True)
        if (ok + bad) % 25 == 0:
            print("progress", ok, bad, flush=True)
    print("fetched", ok, "failed", bad)


def walk(g, prefix=""):
    for k in g:
        v = g[k]
        if isinstance(v, h5py.Dataset):
            print(f"  {prefix}{k}: {v.shape} {v.dtype}", v[:3].tolist() if v.ndim == 1 and len(v) else "")
        else:
            print(f"  {prefix}{k}/ attrs {dict(list(v.attrs.items())[:3])}")
            walk(v, prefix + k + "/")


def inspect():
    files = sorted(os.listdir(CELL))[:2]
    for name in files:
        path = os.path.join(CELL, name)
        print(name, os.path.getsize(path) // 1_000_000, "MB")
        head = open(path, "rb").read(2)
        src = gzip.open(path, "rb") if head == b"\x1f\x8b" else open(path, "rb")
        with src as s:
            data = s.read()
        print("  uncompressed MB", len(data) // 1_000_000, "gzip", head == b"\x1f\x8b")
        with h5py.File(io.BytesIO(data), "r") as f:
            walk(f)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "means":
        means()
    elif mode == "fetch":
        fetch(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        inspect()
