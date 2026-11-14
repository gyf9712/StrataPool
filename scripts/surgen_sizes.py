#!/usr/bin/env python
"""Get each SurGen file's true size from the server and check what is on disk against it.

manifests/surgen_czi.tsv has no sizes, so the downloader trusted each response's own headers, and one
4096-byte response passed as complete. Writes manifests/surgen_czi_sized.tsv for reruns. A final file of
the wrong size goes back to .part, so the rerun resumes it instead of skipping it.
"""
import csv
import os
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/surgen")

with open(os.path.join(ROOT, "manifests/surgen_czi.tsv"), newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
sized, bad, unknown, checked = [], [], [], 0
for r in rows:
    size = ""
    for attempt in range(4):
        try:
            req = urllib.request.Request(r["url"], method="HEAD", headers={"User-Agent": "crc_wsi_repr/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                size = resp.headers.get("Content-Length") or ""
            break
        except OSError:
            time.sleep(30 * (attempt + 1))
    sized.append(dict(url=r["url"], rel_path=r["rel_path"], size=size, md5=""))
    final = os.path.join(RAW, r["rel_path"])
    if not size:
        unknown.append(r["rel_path"])
    elif os.path.exists(final):
        checked += 1
        got = os.path.getsize(final)
        if got != int(size):
            bad.append((r["rel_path"], got, int(size)))
            part = final + ".part"
            if got < int(size) and not os.path.exists(part):
                os.replace(final, part)
    time.sleep(0.2)
with open(os.path.join(ROOT, "manifests/surgen_czi_sized.tsv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["url", "rel_path", "size", "md5"], delimiter="\t")
    w.writeheader()
    w.writerows(sized)
print(f"sizes known {len(rows) - len(unknown)} of {len(rows)}; total {sum(int(s['size']) for s in sized if s['size']) / 1e12:.2f} TB; files on disk checked {checked}; wrong size {len(bad)}")
for b in bad:
    print("wrong size, moved back to .part if short:", *b)
print("unknown", unknown[:20])
