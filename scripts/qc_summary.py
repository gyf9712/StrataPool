#!/usr/bin/env python
"""Summarize results/qc/slides into a table, printed checks and review montages."""
import glob
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QC = os.path.join(ROOT, "results", "qc")
pd.set_option("display.width", 220, "display.max_rows", 80, "display.max_columns", 30)

recs = [json.load(open(f)) | {"_file": os.path.basename(f)[:-5]} for f in glob.glob(os.path.join(QC, "slides", "*.json"))]
d = pd.DataFrame(recs)
d["group"] = d.cohort + "/" + d.tag.astype(str)
tcga = d.cohort == "TCGA"
d.loc[tcga, "tss"] = d[tcga].slide_id.str.split("-").str[1]
d.loc[tcga, "group"] = np.where(d[tcga].mpp.isna(), "TCGA/mpp missing", np.where(d[tcga].mpp < 0.24, "TCGA/mpp 0.2325", "TCGA/mpp 0.25"))
d.drop(columns=["_file"]).to_csv(os.path.join(QC, "slide_qc.tsv"), sep="\t", index=False)

print("slides", len(d), "not opened", int((~d.opened).sum()), "errors", d.error.astype(bool).sum())
print(d[d.error.astype(bool)].groupby("group").error.agg(lambda x: x.str.slice(0, 120).value_counts().head(2).to_dict()).to_dict())
cols = ["tissue_mm2", "tissue_frac", "black_frac", "pen_frac", "laplacian_median", "nuc_diam_p25", "nuc_diam_median", "n_nuclei", "tiles_failed", "file_gb"]
print("\nmedian per group\n", d.groupby("group")[cols].median().round(3).to_string())
print("\ncounts\n", d.groupby("group").size().to_string())
print("\nnuclear p25 diameter quantiles (um); a wrong mpp shifts a group by its error factor\n",
      d.groupby("group").nuc_diam_p25.describe()[["count", "min", "25%", "50%", "75%", "max"]].round(2).to_string())
print("\nnon-tumor-area checks")
print("tissue_mm2 < 1 (literature exclusion floor):", d[d.tissue_mm2 < 1].groupby("group").size().to_dict())
print("tissue_mm2 < 10:", d[d.tissue_mm2 < 10].groupby("group").size().to_dict())
print("pen_frac > 0.05:", d[d.pen_frac > 0.05].groupby("group").size().to_dict())
print("black_frac > 0.1:", d[d.black_frac > 0.1].groupby("group").size().to_dict())
print("tiles_failed > 0:", d[d.tiles_failed.fillna(0) > 0].groupby("group").size().to_dict())
for g, s in d.groupby("group"):
    s = s.dropna(subset=["laplacian_median"])
    if len(s) > 5:
        low = np.exp(np.log(s.laplacian_median.clip(lower=1)).median() - 3 * 1.4826 * np.abs(np.log(s.laplacian_median.clip(lower=1)) - np.log(s.laplacian_median.clip(lower=1)).median()).median())
        print(f"blur outliers in {g}: {(s.laplacian_median < low).sum()} of {len(s)} below {low:.0f}")
od = d.dropna(subset=["od_rgb"]).copy()
od[["od_r", "od_g", "od_b"]] = pd.DataFrame(od.od_rgb.tolist(), index=od.index)
print("\nmean optical density by group\n", od.groupby("group")[["od_r", "od_g", "od_b"]].median().round(3).to_string())
print("OD_G should exceed OD_R in H&E. slides violating:", od[od.od_g < od.od_r].groupby("group").size().to_dict())

hashes = d.dropna(subset=["dhash"])
vals = np.array([[c == "1" for c in h] for h in hashes.dhash])
dist = (vals[:, None, :] != vals[None, :, :]).sum(2) if len(vals) < 3000 else None
if dist is not None:
    idx = np.argwhere(np.triu(dist <= 3, 1))
    pairs = [(hashes.iloc[i].cohort, hashes.iloc[j].cohort, hashes.iloc[i].slide_id[:60], hashes.iloc[j].slide_id[:60], int(dist[i, j])) for i, j in idx]
    print("\nnear-identical thumbnails (dHash <= 3 of 64):", len(pairs))
    for p in pairs[:25]:
        print(" ", p)


def montage(sel, name, per_row=10, cell=220):
    sel = sel.head(100)
    rows = int(np.ceil(len(sel) / per_row))
    if not rows:
        return
    canvas = Image.new("RGB", (per_row * cell, rows * (cell + 16)), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (_, r) in enumerate(sel.iterrows()):
        im = Image.open(os.path.join(QC, "thumbs", r["_file"] + ".png")).convert("RGB")
        im.thumbnail((cell - 4, cell - 4))
        x, y = (k % per_row) * cell, (k // per_row) * (cell + 16)
        canvas.paste(im, (x + 2, y + 16))
        draw.text((x + 2, y + 2), f"{k} {r.tissue_mm2 if pd.notna(r.get('tissue_mm2')) else 'NA'}mm2", fill="black")
    canvas.save(os.path.join(QC, f"montage_{name}.png"))
    print("montage", name, len(sel))


d["_file"] = [r["_file"] for r in recs]
have = d[d.opened & d.get("thumb_shape").notna()]
rng = 0
montage(have[have.group == "TCGA/mpp missing"], "tcga_mpp_missing")
for g, n in (("TCGA/mpp 0.2325", "tcga_mirax"), ("TCGA/mpp 0.25", "tcga_aperio")):
    s = have[have.group == g]
    montage(s.sort_values("tissue_mm2").head(30), n + "_lowtissue")
    montage(s.sample(min(50, len(s)), random_state=rng), n + "_random")
for tag in ("Normal", "Tumor", "unannotated"):
    s = have[(have.cohort == "CPTAC") & (have.tag == tag)]
    montage(s.sample(min(50, len(s)), random_state=rng), "cptac_" + tag)
s = have[have.cohort == "SurGen"]
montage(s, "surgen")
