#!/usr/bin/env python
"""Mid-power CPTAC review: is IDC's Normal tag credible? One 1.5 mm field per slide, by group."""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qc_slides import DicomReader, RAW, tissue_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, "manifests/cptac_slide_crosswalk.tsv"), sep="\t")
GROUPS = [("Normal tag, in Patho-Bench", (d.idc_tag == "Normal") & d.in_pb),
          ("Normal tag, not in Patho-Bench", (d.idc_tag == "Normal") & ~d.in_pb),
          ("Tumor tag, in Patho-Bench", (d.idc_tag == "Tumor") & d.in_pb),
          ("Unannotated, no molecular data", (d.idc_tag == "unannotated") & ~d.molecular)]
N, CELL, FIELD_UM = 20, 200, 1500
canvas = Image.new("RGB", (N // 2 * CELL, len(GROUPS) * 2 * (CELL + 2) + len(GROUPS) * 16), "white")
draw = ImageDraw.Draw(canvas)
y = 0
for name, sel in GROUPS:
    draw.text((2, y + 2), f"{name} (n={int(sel.sum())})", fill="black")
    y += 16
    for k, (_, r) in enumerate(d[sel].sample(min(N, int(sel.sum())), random_state=5).iterrows()):
        rd = DicomReader(os.path.join(RAW, "cptac_coad", r.PatientID, r.SeriesInstanceUID))
        th = rd.thumb(1024)
        mask = cv2.erode(tissue_mask(th)[0].astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        i = np.random.default_rng(k).integers(len(xs))
        side = int(FIELD_UM / rd.mpp)
        x = int(min(max(xs[i] * rd.size[0] / th.shape[1] - side / 2, 0), max(rd.size[0] - side, 0)))
        ty = int(min(max(ys[i] * rd.size[1] / th.shape[0] - side / 2, 0), max(rd.size[1] - side, 0)))
        im = cv2.resize(rd.read(x, ty, min(side, rd.size[0]), min(side, rd.size[1])), (CELL - 2, CELL - 2), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(im), ((k % (N // 2)) * CELL, y + (k // (N // 2)) * (CELL + 2)))
    y += 2 * (CELL + 2)
canvas.save(os.path.join(ROOT, "results/qc/cptac_midpower.png"))
print("saved", canvas.size)
