#!/usr/bin/env python
"""Resumable parallel HTTP download driven by a TSV manifest.

Manifest columns: url, rel_path, size (optional), md5 (optional).
A file appears at its final path only after size and md5 pass, so rerunning the
same command is always safe. Exit codes: 0 all done, 3 some failed, 4 disk full
or quota hit (stops at once so other jobs on the same home are not starved).
"""
import argparse
import csv
import errno
import hashlib
import http.client
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

CHUNK = 4 << 20
RETRIES = 8
DISK_ERRNOS = {errno.ENOSPC, errno.EDQUOT}
stop = threading.Event()


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(CHUNK), b""):
            h.update(buf)
    return h.hexdigest()


def fetch_one(row, out):
    final = os.path.join(out, row["rel_path"])
    part = final + ".part"
    want = int(row["size"]) if row.get("size") else None
    if os.path.exists(final):
        got = os.path.getsize(final)
        if want is None or got == want:
            return "skip", got, ""
        return "failed", got, f"existing file is {got} bytes, manifest says {want}"
    os.makedirs(os.path.dirname(final), exist_ok=True)
    last = ""
    for attempt in range(RETRIES):
        if stop.is_set():
            return "aborted", 0, "stopped after disk error"
        if attempt:
            time.sleep(min(300, 5 * 2 ** attempt))
        off = os.path.getsize(part) if os.path.exists(part) else 0
        total = want
        try:
            req = urllib.request.Request(row["url"], headers={
                "Range": f"bytes={off}-", "User-Agent": "crc_wsi_repr/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status == 206:
                    total = int(r.headers["Content-Range"].split("/")[1])
                    mode = "ab"
                else:
                    total = int(r.headers.get("Content-Length") or want or -1)
                    mode = "wb"
                with open(part, mode) as f:
                    while True:
                        buf = r.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
                        if stop.is_set():
                            return "aborted", 0, "stopped after disk error"
        except urllib.error.HTTPError as e:
            if e.code == 416:
                total = int(e.headers.get("Content-Range", "*/-1").split("/")[1])
            elif e.code in (400, 401, 403, 404, 410):
                return "failed", 0, f"HTTP {e.code}"
            else:
                last = f"HTTP {e.code}"
                continue
        except OSError as e:
            if e.errno in DISK_ERRNOS:
                stop.set()
                return "disk_full", 0, str(e)
            last = repr(e)
            continue
        except http.client.HTTPException as e:
            last = repr(e)
            continue

        got = os.path.getsize(part)
        expected = want if want is not None else total
        if expected is not None and expected >= 0 and got != expected:
            if got > expected:
                os.remove(part)
            last = f"short or oversize transfer: {got} of {expected}"
            continue
        if row.get("md5") and md5sum(part) != row["md5"]:
            os.remove(part)
            last = "md5 mismatch"
            continue
        os.replace(part, final)
        return "ok", got, ""
    return "failed", 0, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("outdir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows")
    a = ap.parse_args()

    with open(a.manifest, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if a.limit:
        rows = rows[:a.limit]
    status_path = a.manifest + ".status.tsv"
    counts, done, t0, results = {}, 0, time.time(), []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_one, r, a.outdir): r for r in rows}
        for fu in as_completed(futs):
            r = futs[fu]
            try:
                st, n, msg = fu.result()
            except Exception as e:
                st, n, msg = "failed", 0, repr(e)
            counts[st] = counts.get(st, 0) + 1
            done += 1
            results.append((r["rel_path"], st, n, msg))
            print(f"[{done}/{len(rows)} {time.time() - t0:.0f}s] {st} {r['rel_path']} {n / 1e9:.2f}GB {msg}", flush=True)
    with open(status_path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["rel_path", "status", "bytes", "message"])
        w.writerows(sorted(results))
    print("SUMMARY", a.manifest, counts, flush=True)
    if counts.get("disk_full"):
        sys.exit(4)
    if counts.get("failed") or counts.get("aborted"):
        sys.exit(3)


if __name__ == "__main__":
    main()
