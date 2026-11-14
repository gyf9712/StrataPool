#!/usr/bin/env python
"""Tile-level review sheets at 0.5 um/px, plus thumbnails of slides flagged by qc_summary."""
import hashlib
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qc_slides import CziReader, DicomReader, OpenSlideReader, RAW, tissue_mask

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QC = os.path.join(ROOT, "results", "qc")
d = pd.read_csv(os.path.join(QC, "slide_qc.tsv"), sep="\t")
d["key"] = [c + "__" + hashlib.md5(s.encode()).hexdigest()[:10] for c, s in zip(d.cohort, d.slide_id)]


def path_of(r):
    if r.cohort == "TCGA":
        return os.path.join(RAW, "tcga_coadread", r.tag, r.slide_id + ".svs"), OpenSlideReader
    if r.cohort == "CPTAC":
        return os.path.join(RAW, "cptac_coad", *r.slide_id.split("::")), DicomReader
    return os.path.join(RAW, "surgen", r.tag + "_WSIs", r.slide_id + ".czi"), CziReader


def tiles_for(group, n_slides, per_slide, rng):
    s = d[(d.group == group) & d.tissue_mm2.notna() & (d.tissue_mm2 > 10)]
    s = s.sample(min(n_slides, len(s)), random_state=7)
    out = []
    for _, r in s.iterrows():
        path, cls = path_of(r)
        reader = cls(path)
        th = reader.thumb(1024)
        mask, _ = tissue_mask(th)
        mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        side = int(round(256 / reader.mpp))
        for i in rng.choice(len(xs), per_slide, replace=False):
            x = int(min(max(xs[i] * reader.size[0] / th.shape[1] - side / 2, 0), reader.size[0] - side))
            y = int(min(max(ys[i] * reader.size[1] / th.shape[0] - side / 2, 0), reader.size[1] - side))
            out.append(cv2.resize(reader.read(x, y, side, side), (512, 512), interpolation=cv2.INTER_AREA))
    return out


def sheet(groups, name, n_slides=8, per_slide=1, cell=256):
    rng = np.random.default_rng(11)
    canvas = Image.new("RGB", (n_slides * per_slide * cell + 150, len(groups) * cell), "white")
    draw = ImageDraw.Draw(canvas)
    for row, g in enumerate(groups):
        draw.text((2, row * cell + 110), g, fill="black")
        for col, t in enumerate(tiles_for(g, n_slides, per_slide, rng)):
            canvas.paste(Image.fromarray(t).resize((cell - 2, cell - 2)), (150 + col * cell, row * cell))
    canvas.save(os.path.join(QC, f"tiles_{name}.png"))


sheet(["TCGA/mpp 0.25", "TCGA/mpp 0.2325", "SurGen/SR386"], "ffpe_reference")
sheet(["CPTAC/Tumor", "CPTAC/unannotated", "CPTAC/Normal"], "cptac")

flag = pd.concat([
    d[d.slide_id.str.contains("TCGA-A6-6653-01Z-00-DX1|TCGA-D5-6898-01Z-00-DX1")].assign(why="near-identical pair"),
    d[d.tissue_mm2 < 1].assign(why="tissue<1mm2"),
    d[d.od_rgb.notna() & d.od_rgb.fillna("[0,0,0]").astype(str).str.strip("[]").str.split(",").map(lambda v: float(v[1]) < float(v[0]))].assign(why="OD_G<OD_R"),
])
print(flag[["why", "cohort", "slide_id", "tissue_mm2", "file_gb", "width", "height", "mpp", "od_rgb"]].to_string())
canvas = Image.new("RGB", (len(flag) * 300, 320), "white")
draw = ImageDraw.Draw(canvas)
for k, (_, r) in enumerate(flag.iterrows()):
    im = Image.open(os.path.join(QC, "thumbs", r.key + ".png")).convert("RGB")
    im.thumbnail((296, 296))
    canvas.paste(im, (k * 300 + 2, 20))
    draw.text((k * 300 + 2, 2), f"{r.why} {r.slide_id[:22]}", fill="black")
canvas.save(os.path.join(QC, "flagged.png"))

meta = pd.read_csv(os.path.join(ROOT, "manifests/tcga_coadread_dx.meta.tsv"), sep="\t")
missing = d[(d.cohort == "TCGA") & d.mpp.isna()].slide_id
cases = meta[meta.slide_id.isin(missing)].case
others = meta[meta.case.isin(cases) & ~meta.slide_id.isin(missing)]
print("\nmissing-mpp slides", len(missing), "cases", cases.nunique(), "cases with another usable slide", others.case.nunique())
t = pd.read_csv(os.path.join(ROOT, "manifests/targets_long.csv"), low_memory=False)
t = t[t.patient_id.isin("TCGA::" + cases) & t.value.notna()]
print("labels lost if these cases drop out:", t.groupby("task").value.agg(["size", "sum"]).astype(int).to_dict("index"))
c = d[d.cohort == "CPTAC"].copy()
c["patient"] = c.slide_id.str.split("::").str[0]
s = pd.read_csv(os.path.join(ROOT, "data/labels/cbioportal/coad_cptac_2019/data_clinical_sample.txt"), sep="\t", comment="#")
mol = set(s.PATIENT_ID)
print("\nCPTAC series per tag for molecular patients:", c[c.patient.isin(mol)].groupby("tag").size().to_dict())
print("molecular patients having any non-Normal series:", c[c.patient.isin(mol) & (c.tag != "Normal")].patient.nunique(), "of", len(mol))
print("non-molecular patients", c[~c.patient.isin(mol)].patient.nunique(), "their tags", c[~c.patient.isin(mol)].groupby("tag").size().to_dict())
