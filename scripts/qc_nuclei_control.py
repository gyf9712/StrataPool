#!/usr/bin/env python
"""Can the nuclear-size test detect a wrong mpp? Run it as claimed and with a deliberate 2x error.

The simulated error tells the reader the slide's mpp is half its real value, so tiles are read
twice as wide and nuclei come out half as big. Area floors vary because a floor can hide the shift.
"""
import hashlib
import os
import sys
import warnings

import cv2
import numpy as np
import pandas as pd
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import binary_opening, disk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qc_slides import CziReader, DicomReader, OpenSlideReader, RAW, tissue_mask

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, "results/qc/slide_qc.tsv"), sep="\t")
GROUPS = {"TCGA/mpp 0.25": 40, "TCGA/mpp 0.2325": 40, "CPTAC/Tumor": 25, "SurGen/SR386": 16}
FLOORS = (1, 4, 8)


def reader_for(r):
    if r.cohort == "TCGA":
        return OpenSlideReader(os.path.join(RAW, "tcga_coadread", r.tag, r.slide_id + ".svs"))
    if r.cohort == "CPTAC":
        return DicomReader(os.path.join(RAW, "cptac_coad", *r.slide_id.split("::")))
    return CziReader(os.path.join(RAW, "surgen", r.tag + "_WSIs", r.slide_id + ".czi"))


def blobs(tile):
    h = rgb2hed(tile)[:, :, 0]
    if h.max() <= h.min():
        return np.array([])
    bw = binary_opening(h > threshold_otsu(h), disk(1))
    return np.array([p.area * 0.0625 for p in regionprops(label(bw)) if p.solidity > 0.85])


rows = []
for g, n in GROUPS.items():
    s = d[(d.group == g) & (d.tissue_mm2 > 10)]
    for _, r in s.sample(min(n, len(s)), random_state=3).iterrows():
        rd = reader_for(r)
        th = rd.thumb(1024)
        mask = cv2.erode(tissue_mask(th)[0].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        rng = np.random.default_rng(int(hashlib.md5(r.slide_id.encode()).hexdigest()[:8], 16))
        pick = rng.choice(len(xs), 6, replace=False)
        for mode, factor in (("claimed", 1.0), ("simulated mpp 2x wrong", 0.5)):
            mpp = rd.mpp * factor
            side = int(round(128 / mpp))
            areas = []
            for i in pick:
                x = int(min(max(xs[i] * rd.size[0] / th.shape[1] - side / 2, 0), rd.size[0] - side))
                y = int(min(max(ys[i] * rd.size[1] / th.shape[0] - side / 2, 0), rd.size[1] - side))
                areas.append(blobs(cv2.resize(rd.read(x, y, side, side), (512, 512), interpolation=cv2.INTER_AREA)))
            a = np.concatenate(areas) if areas else np.array([])
            rec = dict(group=g, mode=mode, n_blobs=len(a))
            for floor in FLOORS:
                k = a[a >= floor]
                rec[f"diam_p50_floor{floor}"] = 2 * (np.median(k) / np.pi) ** 0.5 if len(k) else np.nan
                rec[f"kept_frac_floor{floor}"] = len(k) / max(len(a), 1)
            rows.append(rec)
    print("done", g, flush=True)
t = pd.DataFrame(rows)
print(t.groupby(["group", "mode"]).median(numeric_only=True).round(2).to_string())
ref = t[(t.group == "TCGA/mpp 0.25") & (t["mode"] == "claimed")].median(numeric_only=True)
print("\nratio to TCGA 0.25 as claimed (a true 2x error should be near 0.5)")
print((t.groupby(["group", "mode"]).median(numeric_only=True)[[f"diam_p50_floor{f}" for f in FLOORS]] / ref[[f"diam_p50_floor{f}" for f in FLOORS]]).round(2).to_string())
