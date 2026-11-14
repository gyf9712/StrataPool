#!/usr/bin/env python
"""Tile features and tissue heads for several foundation models on one tile grid. Protocol: FM_BENCHMARK_PROTOCOL.md. Uses no labels other than the NCT tissue classes.

extract: HEST tissue, 256 px at 20x, no overlap, for TCGA Aperio, SR386 and CPTAC; shards by a hash of the slide key, and finished outputs are skipped.
head ENC: nine-class head on NCT with the settings of scripts/tissue_classifier.py. check: tile counts must agree across encoders.
"""
import argparse
import hashlib
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import external_extract as ee
import pilot_extract as px
from trident.wsi_objects.WSIFactory import load_wsi

ENCODERS = ("uni_v2", "conch_v1", "conch_v15", "virchow2", "gigapath")
TITAN = "MahmoodLab/TITAN"
HEADS = os.path.join(ROOT, "results/tissue/fm")
NCT = os.path.join(ROOT, "data/raw/nct_crc")
GRID = "hest_physical"
LOCKS = os.path.join(ee.OWN, "locks_fm")
STALE = 40 * 60


def encoder(name):
    if name == "conch_v15":
        return px.patch_factory(name, weights_path=hf_hub_download(TITAN, "conch_v1_5_pytorch_model.bin"))
    return px.patch_factory(name)


def tcga_keys():
    """The Aperio patients and slides of every TCGA analysis in this project."""
    import cell_vs_embedding as cv
    meta, _, _, _, _, keys = cv.load()
    return [k for k, site in zip(keys, meta.site) if site not in ("AA", "AG")]


def tcga_slides():
    m = pd.read_csv(os.path.join(ROOT, "manifests/tcga_coadread_dx.meta.tsv"), sep="\t")
    m["upper"] = m.slide_id.str.upper()
    m = m.set_index("upper").loc[tcga_keys()]
    return pd.DataFrame(dict(slide_key=m.slide_id.values, stratum="TCGA", kind="svs", path=[os.path.join(ROOT, "data/raw/tcga_coadread", p, f"{s}.svs") for p, s in zip(m.project, m.slide_id)]))


def slides(cohort):
    return tcga_slides() if cohort == "tcga" else ee.slides(cohort)


def open_slide(r, tissue_seg_path=None):
    if r.kind != "svs":
        return ee.open_slide(r, tissue_seg_path)
    wsi = load_wsi(r.path, name=r.slide_key, lazy_init=False, tissue_seg_path=tissue_seg_path, max_workers=ee.WORKERS)
    wsi.name = r.slide_key
    return wsi


def extract(a):
    px.OUT, px.open_slide = ee.OWN, open_slide
    px.log_path = os.path.join(ee.OWN, f"run_log_fm_{a.shard}.jsonl")
    device = "cuda:0"
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    t = pd.concat([slides(c) for c in a.cohorts.split(",")], ignore_index=True)
    if a.limit:
        t = t.groupby("stratum").head(a.limit)
    t = t[[int(hashlib.md5(k.encode()).hexdigest(), 16) % a.shards == a.shard for k in t.slide_key]]
    print("slides", t.stratum.value_counts().to_dict(), "shard", a.shard, "of", a.shards, flush=True)
    models = {"hest": px.segmentation_model_factory("hest")}
    encs = {n: encoder(n).to(device).eval() for n in ENCODERS}
    for i, r in enumerate(t.itertuples()):
        print(i, r.slide_key[:40], flush=True)
        px.step(r, "seg_hest", lambda: px.segment("hest", r, models, device))
        coords = px.step(r, "coords_hest_256", lambda: px.tile("hest", r, 256))
        if coords:
            for n, enc in encs.items():
                px.step(r, f"feat_{n}", lambda: px.features(r, enc, n, coords, GRID, device))
    print("complete", flush=True)


def claim(p):
    """Atomic across queues. A lock older than STALE came from a killed job: no single task runs that long."""
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for _ in range(2):
        try:
            os.close(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(p) < STALE:
                    return False
                os.unlink(p)
            except FileNotFoundError:
                pass
    return False


def release(p):
    try:
        os.unlink(p)
    except FileNotFoundError:
        pass


def feature_path(enc, key, grid=GRID):
    return os.path.join(ee.OWN, "features", grid, enc, f"{key}.h5")


def lock_dir(enc, grid):
    return os.path.join(LOCKS, enc if grid == GRID else f"{grid}__{enc}")


def work(a):
    """Takes any free slide and encoder, so jobs in different queues share the list. Exit 3 means time ran out with work left, for jobs that resubmit themselves."""
    start = time.time()
    tag = os.environ.get("LSB_JOBID", "local") + "_" + os.environ.get("LSB_JOBINDEX", "0")
    px.OUT, px.open_slide = ee.OWN, open_slide
    px.log_path = os.path.join(ee.OWN, f"run_log_fm_{tag}.jsonl")
    device = "cuda:0"
    print("GPU", torch.cuda.get_device_name(0), "encoders", a.encs, flush=True)
    t = list(pd.concat([slides(c) for c in a.cohorts.split(",")], ignore_index=True).itertuples())
    encs, models, done = {}, {}, 0
    rng = np.random.default_rng(int(hashlib.md5(tag.encode()).hexdigest(), 16) % 2 ** 32)
    names = a.encs.split(",")
    grid, px_size = a.grid, a.px
    left = lambda: [(r, n) for r in t for n in names if not os.path.exists(feature_path(n, r.slide_key, grid)) and not os.path.exists(os.path.join(lock_dir(n, grid), f"{r.slide_key}.failed"))]
    while True:
        todo = left()
        print("minutes", round((time.time() - start) / 60, 1), "tasks left", len(todo), "done here", done, flush=True)
        if not todo:
            sys.exit(0)
        took = 0
        for i in rng.permutation(len(todo)):
            if (time.time() - start) / 60 > a.max_minutes:
                print("time limit, stopping cleanly", flush=True)
                sys.exit(3)
            r, n = todo[i]
            lock = os.path.join(lock_dir(n, grid), f"{r.slide_key}.lock")
            if os.path.exists(feature_path(n, r.slide_key, grid)) or not claim(lock):
                continue
            try:
                coords = os.path.join(ee.OWN, f"coords/hest_{px_size}px/patches", f"{r.slide_key}_patches.h5")
                if not os.path.exists(coords):
                    seg = os.path.join(LOCKS, f"seg_{px_size}", f"{r.slide_key}.lock")
                    if not claim(seg):
                        continue
                    models.setdefault("hest", px.segmentation_model_factory("hest"))
                    px.step(r, "seg_hest", lambda: px.segment("hest", r, models, device))
                    coords = px.step(r, f"coords_hest_{px_size}", lambda: px.tile("hest", r, px_size))
                    release(seg)
                if coords:
                    if n not in encs:
                        encs[n] = encoder(n).to(device).eval()
                    out = px.step(r, f"feat_{n}_{grid}", lambda: px.features(r, encs[n], n, coords, grid, device))
                    done += int(bool(out))
                else:
                    out = None
                if not out:
                    open(os.path.join(lock_dir(n, grid), f"{r.slide_key}.failed"), "w").close()
                took += 1
            finally:
                release(lock)
        if not took:
            if a.short:
                print("nothing free", flush=True)
                sys.exit(0)
            time.sleep(120)


def check(a):
    for c in a.cohorts.split(","):
        t = slides(c)
        if a.limit:
            t = t.head(a.limit)
        missing, bad, shapes = {n: 0 for n in ENCODERS}, 0, {}
        for k in t.slide_key:
            c_path = os.path.join(ee.OWN, "coords/hest_256px/patches", f"{k}_patches.h5")
            if not os.path.exists(c_path):
                bad += 1
                continue
            with h5py.File(c_path, "r") as f:
                n_coords = len(f["coords"])
            for n in ENCODERS:
                p = os.path.join(ee.OWN, "features", GRID, n, f"{k}.h5")
                if not os.path.exists(p):
                    missing[n] += 1
                    continue
                try:
                    with h5py.File(p, "r") as f:
                        x = np.squeeze(f["features"][:])
                except OSError as e:
                    print("unreadable, remove and rerun", n, k[:40], repr(e)[:80], flush=True)
                    bad += 1
                    continue
                shapes.setdefault(n, x.shape[-1])
                bad += int(len(x) != n_coords or not np.isfinite(x).all())
        print(c, "slides", len(t), "missing", missing, "tile count or non-finite mismatches", bad, "dimensions", shapes, flush=True)


@torch.inference_mode()
def encode(enc, folder, cache, device):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["x"], z["y"], [str(c) for c in z["classes"]]
    data = ImageFolder(folder, transform=enc.eval_transforms)
    xs, ys = [], []
    for i, (img, y) in enumerate(DataLoader(data, batch_size=128, num_workers=7, pin_memory=True)):
        with torch.autocast("cuda", dtype=enc.precision, enabled=enc.precision != torch.float32):
            xs.append(enc(img.to(device)).float().cpu().numpy())
        ys.append(y.numpy())
        if i % 100 == 0:
            print(os.path.basename(folder), i * 128, "of", len(data), flush=True)
    x, y = np.concatenate(xs), np.concatenate(ys)
    np.savez(cache, x=x, y=y, classes=np.array(data.classes))
    return x, y, list(data.classes)


def head(a):
    os.makedirs(HEADS, exist_ok=True)
    device = "cuda:0"
    enc = encoder(a.enc).to(device).eval()
    xtr, ytr, classes = encode(enc, os.path.join(NCT, "NCT-CRC-HE-100K-NONORM"), os.path.join(HEADS, f"{a.enc}_train.npz"), device)
    xva, yva, val_classes = encode(enc, os.path.join(NCT, "CRC-VAL-HE-7K"), os.path.join(HEADS, f"{a.enc}_val.npz"), device)
    assert classes == val_classes, (classes, val_classes)
    scaler = StandardScaler().fit(xtr)
    clf = LogisticRegression(C=0.1, max_iter=500).fit(scaler.transform(xtr), ytr)
    print(a.enc, "iterations", clf.n_iter_.tolist())
    print(classification_report(yva, clf.predict(scaler.transform(xva)), target_names=classes, digits=3))
    np.savez(os.path.join(HEADS, f"{a.enc}.npz"), coef=clf.coef_, intercept=clf.intercept_, mean=scaler.mean_, scale=scaler.scale_, classes=np.array(classes))
    print("head saved", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["extract", "work", "head", "check"])
    ap.add_argument("--cohorts", default="tcga,sr386,cptac")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--enc", default="")
    ap.add_argument("--encs", default=",".join(ENCODERS))
    ap.add_argument("--max-minutes", type=float, default=2700)
    ap.add_argument("--short", action="store_true", help="exit when nothing is free, instead of waiting for locks held elsewhere")
    ap.add_argument("--px", type=int, default=256, help="tile size in pixels at 20x; 512 for the TITAN input")
    ap.add_argument("--grid", default=GRID, help="feature folder name; hest_physical_512 for the TITAN input")
    a = ap.parse_args()
    dict(extract=extract, work=work, head=head, check=check)[a.mode](a)


if __name__ == "__main__":
    main()
