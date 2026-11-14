"""The distance panels of the spatial sheets look uniform. Are the stored distances flat, or only the drawing? Also how speckled is the class map?"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = os.path.expanduser("~/crc_wsi_repr")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_spatial import ramp

t = pd.read_csv(os.path.join(ROOT, "results/pilot/spatial/hest_256px.tsv.gz"), sep="\t")
pd.set_option("display.width", 200, "display.max_rows", 100)
rows = []
for (stratum, slide), g in t.groupby(["stratum", "slide"]):
    h, w = g.gy.max() + 1, g.gx.max() + 1
    cls = np.full((h, w), -1)
    cls[g.gy, g.gx] = g.cls
    # Share of tiles whose class differs from the majority of their eight neighbours: 0 is smooth, near 1 is noise.
    diff = []
    for y, x, c in zip(g.gy.values, g.gx.values, g.cls.values):
        nb = cls[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].ravel()
        nb = nb[nb >= 0]
        diff.append(np.bincount(nb).argmax() != c)
    rows.append(dict(stratum=stratum, tiles=len(g), edge_p10=g.edge_um.quantile(.1), edge_p50=g.edge_um.median(), edge_p90=g.edge_um.max(), edge_levels=g.edge_um.nunique(), tumor_p50=g.dist_tumor_um.median(), tumor_max=g.dist_tumor_um.max(), speckle=np.mean(diff), colours=len(np.unique(ramp(g.edge_um.values, 3000), axis=0))))
r = pd.DataFrame(rows)
print(r.round(3).to_string())
print(r.groupby("stratum")[["edge_p50", "edge_p90", "tumor_p50", "speckle", "colours"]].median().round(3).to_string())
v = np.array([0, 128, 512, 1024, 2048, 3000.0])
print("ramp test", ramp(v, 3000).tolist())
k = (np.clip(v / 3000, 0, 1) * 255).astype(np.uint8)
print("colormap shape for 1-D input", cv2.applyColorMap(k, cv2.COLORMAP_VIRIDIS).shape)
