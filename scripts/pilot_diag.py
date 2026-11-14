#!/usr/bin/env python
"""Two diagnostics the pilot raised.

A. Why the GrandQC artifact model empties slides: pixel share of each class on tissue tiles.
   On CZI, repeated from a higher-resolution read, in case the stored pyramid is what looks blurred.
B. Whether DataLoader workers return the same pixels as a serial read, and how much faster they
   are. Every tile is hashed, so a shared file offset shows up as a mismatch.
"""
import hashlib
import os
import sys
import time
import warnings

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from trident.segmentation_models.load import segmentation_model_factory
from trident.wsi_objects.CZIWSI import CZIWSI
from trident.wsi_objects.WSIFactory import load_wsi
from trident.wsi_objects.WSIPatcherDataset import WSIPatcherDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wsidicom_reader import ForkSafeCZIWSI, WsiDicomWSI

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["none", "normal", "fold", "dark", "pen", "edge_bubble", "oof", "background"]
pd.set_option("display.width", 200, "display.max_columns", 20)
d = pd.read_csv(os.path.join(ROOT, "manifests/pilot_slides.tsv"), sep="\t")
first = d.groupby("stratum").head(1)


def open_slide(r, czi=ForkSafeCZIWSI, workers=0):
    if r.kind == "dicom":
        return WsiDicomWSI(r.path, max_workers=workers, name=r.slide_key, lazy_init=False)
    if r.kind == "czi":
        return czi(r.path, max_workers=workers, name=r.slide_key, lazy_init=False)
    return load_wsi(r.path, name=r.slide_key, lazy_init=False)


def tissue_coords(wsi, um, n, seed=0):
    """Level-0 corners of n tiles of side um microns, centred on saturated thumbnail pixels."""
    side = 1024
    tw, th = (side, max(1, side * wsi.height // wsi.width)) if wsi.width > wsi.height else (max(1, side * wsi.width // wsi.height), side)
    sat = cv2.cvtColor(np.asarray(wsi.get_thumbnail((tw, th)).convert("RGB")), cv2.COLOR_RGB2HSV)[:, :, 1]
    ys, xs = np.nonzero(sat > 30)
    pick = np.random.default_rng(seed).choice(len(xs), min(n, len(xs)), replace=False)
    lv0 = um / wsi.mpp
    x = np.clip(xs[pick] * wsi.width / tw - lv0 / 2, 0, wsi.width - lv0)
    y = np.clip(ys[pick] * wsi.height / th - lv0 / 2, 0, wsi.height - lv0)
    return np.stack([x, y], 1).astype(int)


@torch.inference_mode()
def class_shares(model, tiles, device):
    counts = np.zeros(8)
    for i in range(0, len(tiles), 16):
        batch = torch.stack([model.eval_transforms(t) for t in tiles[i:i + 16]]).to(device)
        pred = model.model.predict(batch).argmax(1).cpu().numpy()
        counts += np.bincount(pred.ravel(), minlength=8)[:8]
    return counts / counts.sum()


def part_a():
    device = "cuda:0"
    model = segmentation_model_factory("grandqc_artifact", remove_penmarks_only=False).to(device).eval()
    rows = []
    for r in first.itertuples():
        wsi = open_slide(r)
        xy = tissue_coords(wsi, 512.0, 48)
        lv0 = int(round(512.0 / wsi.mpp))
        coarse = next((i for i, ds in reversed(list(enumerate(wsi.level_downsamples))) if ds <= lv0 / 512), 0)
        n = int(round(lv0 / float(wsi.level_downsamples[coarse])))
        tiles = [cv2.resize(np.asarray(wsi.read_region((int(x), int(y)), coarse, (n, n), read_as="numpy"))[:, :, :3], (512, 512), interpolation=cv2.INTER_LANCZOS4) for x, y in xy]
        rows.append(dict(stratum=r.stratum, read="pyramid", level_ds=float(wsi.level_downsamples[coarse]), **dict(zip(CLASSES, class_shares(model, tiles, device)))))
        if r.kind == "czi":
            tiles = [cv2.resize(np.asarray(wsi.read_region((int(x), int(y)), 1, (lv0 // 2, lv0 // 2), read_as="numpy"))[:, :, :3], (512, 512), interpolation=cv2.INTER_AREA) for x, y in xy[:16]]
            rows.append(dict(stratum=r.stratum, read="level 1 resized", level_ds=2.0, **dict(zip(CLASSES, class_shares(model, tiles, device)))))
        wsi.release()
        print("A", r.stratum, flush=True)
    print(pd.DataFrame(rows).round(3).to_string())


def hashes(wsi, xy, workers):
    patcher = wsi.create_patcher(patch_size=256, src_mag=wsi.mag, dst_mag=20, custom_coords=xy)
    loader = DataLoader(WSIPatcherDataset(patcher, None), batch_size=64, num_workers=workers, multiprocessing_context="fork" if workers else None)
    t0 = time.time()
    out = []
    for imgs, _ in loader:
        out += [hashlib.sha1(np.asarray(im).tobytes()).hexdigest() for im in imgs]
    return out, len(out) / (time.time() - t0)


def part_b():
    rows = []
    kinds = [("czi", "SR1482 metastasis"), ("czi", "SR386 no black region"), ("dicom", "CPTAC Tumor tag"), ("svs", "TCGA Aperio clean"), ("mrxs", "TCGA Mirax AA")]
    for kind, stratum in kinds:
        r = first[first.stratum == stratum].iloc[0]
        wsi = open_slide(r)
        xy = tissue_coords(wsi, 128.0, 512)
        wsi.release()
        base = None
        for label, workers, czi in (("serial", 0, ForkSafeCZIWSI), ("reopen 4", 4, ForkSafeCZIWSI), ("reopen 8", 8, ForkSafeCZIWSI), ("shared handle 8", 8, CZIWSI)):
            if label.startswith("shared") and kind != "czi":
                continue
            wsi = open_slide(r, czi=czi, workers=workers)
            try:
                got, rate = hashes(wsi, xy, workers)
                base = got if base is None else base
                rows.append(dict(stratum=stratum, reader=label, tiles_per_s=round(rate, 1), mismatched=sum(a != b for a, b in zip(base, got)), n=len(got)))
            except Exception as e:
                rows.append(dict(stratum=stratum, reader=label, error=repr(e)[:120]))
            wsi.release()
            print("B", rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    part_a()
    part_b()
