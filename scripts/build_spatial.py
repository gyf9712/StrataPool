#!/usr/bin/env python
"""Spatial table for each accepted UNI2-h tile on the pilot slides: results/pilot/spatial/hest_256px.tsv.gz.

Absolute slide position means nothing and differs by how a slide was mounted, so positions are physical
and relative to the tissue piece. Pieces are separated first because the gap between sections is arbitrary.
Compartments come from the tissue head; dist_tumor_um is measured within the piece. edge_um is
distance to the tissue edge, which is not the invasive margin. Absent tiles count as outside tissue, so a
mosaic gap also reads as an edge.
"""
import os
import sys

import cv2
import h5py
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_gate import keep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "pilot")
TILE_UM = 128.0
GAP_UM = 500.0
EIGHT = np.ones((3, 3), bool)
COLORS = {"ADI": (250, 230, 120), "BACK": (235, 235, 235), "DEB": (120, 90, 60), "LYM": (60, 60, 200), "MUC": (120, 220, 220), "MUS": (230, 150, 170), "NORM": (70, 170, 70), "STR": (240, 170, 60), "TUM": (200, 30, 30)}


def classify(x, head):
    z = (x - head["mean"]) / head["scale"]
    logits = z @ head["coef"].T + head["intercept"]
    p = np.exp(logits - logits.max(1, keepdims=True))
    return logits.argmax(1), p / p.sum(1, keepdims=True)


def grid_of(xy, lv0):
    g = (xy - xy.min(0)) / lv0
    idx = np.round(g).astype(int)
    return idx, float(np.abs(g - idx).max())


def spatial(xy, lv0, cls, tum, tissue_cls):
    idx, residual = grid_of(xy, lv0)
    h, w = idx[:, 1].max() + 3, idx[:, 0].max() + 3
    occ = np.zeros((h, w), bool)
    gy, gx = idx[:, 1] + 1, idx[:, 0] + 1
    occ[gy, gx] = True
    # Close gaps up to GAP_UM so folds and tears inside one section stay one piece.
    grown = ndimage.binary_dilation(occ, EIGHT, iterations=max(1, round(GAP_UM / 2 / TILE_UM)))
    labels = ndimage.label(grown, EIGHT)[0]
    comp = labels[gy, gx]
    edge = ndimage.distance_transform_edt(occ) * TILE_UM
    tumour = np.zeros((h, w), bool)
    tumour[gy[cls == tum], gx[cls == tum]] = True
    tissue = np.zeros((h, w), bool)
    tissue[gy[tissue_cls], gx[tissue_cls]] = True
    dist = np.full(len(xy), np.nan)
    for c in np.unique(comp):
        m = comp == c
        here = tumour & (labels == c)
        if here.any():
            dist[m] = ndimage.distance_transform_edt(~here)[gy[m], gx[m]] * TILE_UM
    # Tumour tiles touching non-tumour tissue, the only margin estimate these maps support.
    border = ndimage.binary_dilation(tissue & ~tumour, EIGHT) & tumour
    t = pd.DataFrame(dict(gx=gx - 1, gy=gy - 1, x_um=(xy[:, 0] * TILE_UM / lv0).round(1), y_um=(xy[:, 1] * TILE_UM / lv0).round(1), piece=comp, edge_um=edge[gy, gx].round(0), dist_tumor_um=np.round(dist, 0), tumor_border=border[gy, gx].astype(int)))
    sizes = t.groupby("piece").piece.transform("size")
    t["piece_tiles"] = sizes
    t["rel_x_um"] = (t.x_um - t.groupby("piece").x_um.transform("mean")).round(1)
    t["rel_y_um"] = (t.y_um - t.groupby("piece").y_um.transform("mean")).round(1)
    dup = int(len(t) - len(t[["gx", "gy"]].drop_duplicates()))
    return t, residual, dup, h, w


def panel(t, value, h, w, cell=2):
    im = np.full((h, w, 3), 255, np.uint8)
    im[t.gy + 1, t.gx + 1] = value
    return cv2.resize(im, (w * cell, h * cell), interpolation=cv2.INTER_NEAREST)


def ramp(v, top):
    k = np.clip(np.nan_to_num(v, nan=top) / top, 0, 1)
    return cv2.applyColorMap((k * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_VIRIDIS)[:, 0, ::-1]


def sheet(t, classes, h, w):
    pieces = cv2.applyColorMap(((t.piece.values * 67) % 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_HSV)[:, 0, ::-1]
    tissue = np.array([COLORS[classes[c]] for c in t.cls.values], np.uint8)
    panels = [panel(t, pieces, h, w), panel(t, tissue, h, w), panel(t, ramp(t.edge_um.values, 3000), h, w), panel(t, ramp(t.dist_tumor_um.values, 3000), h, w)]
    return np.concatenate(panels, 1)


def main():
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
    os.makedirs(os.path.join(OUT, "spatial"), exist_ok=True)
    head = dict(np.load(os.path.join(ROOT, "results/tissue/head.npz"), allow_pickle=True))
    classes = list(head["classes"])
    tum, back = classes.index("TUM"), classes.index("BACK")
    d = pd.read_csv(os.path.join(ROOT, "manifests/pilot_slides.tsv"), sep="\t")
    gate = pd.read_csv(os.path.join(OUT, "gate/hest_256px.tsv.gz"), sep="\t")
    parts, summary = [], []
    rendered = []
    for r in d.itertuples():
        p = os.path.join(OUT, "features/hest_physical/uni_v2", f"{r.slide_key}.h5")
        c = os.path.join(OUT, "coords/hest_256px/patches", f"{r.slide_key}_patches.h5")
        if not (os.path.exists(p) and os.path.exists(c)):
            print("missing", r.stratum, r.slide_key[:30])
            continue
        with h5py.File(c, "r") as f:
            coords, lv0 = f["coords"][:], float(f["coords"].attrs["patch_size_level0"])
        with h5py.File(p, "r") as f:
            feats = f["features"][:]
        assert len(coords) == len(feats), r.slide_key
        g = gate[gate.slide == r.slide_key]
        assert len(g) == len(coords) and (g.x.values == coords[:, 0]).all(), r.slide_key
        ok = keep(g).values
        coords, feats = coords[ok], feats[ok]
        cls, prob = classify(feats, head)
        t, residual, dup, h, w = spatial(coords, lv0, cls, tum, cls != back)
        t.insert(0, "slide", r.slide_key)
        t.insert(1, "stratum", r.stratum)
        t["x"], t["y"], t["cls"], t["p_tumor"] = coords[:, 0], coords[:, 1], cls, prob[:, tum].round(3)
        parts.append(t)
        big = t.piece_tiles.max()
        summary.append(dict(stratum=r.stratum, tiles=len(t), dropped_by_gate=round(1 - ok.mean(), 3), pieces=t.piece.nunique(), pieces_ge_100=t[t.piece_tiles >= 100].piece.nunique(), largest_piece=round(big / len(t), 2), grid_residual=round(residual, 3), duplicate_cells=dup, **{classes[i]: round((cls == i).mean(), 3) for i in range(len(classes))}, tumor_border_of_tumor=round(t[t.cls == tum].tumor_border.mean(), 3) if (cls == tum).any() else np.nan, median_edge_um=t.edge_um.median()))
        if r.stratum not in [x[0] for x in rendered]:
            rendered.append((r.stratum, r.slide_key, sheet(t, classes, h, w)))
        print("done", r.stratum, r.slide_key[:30], flush=True)
    pd.concat(parts).to_csv(os.path.join(OUT, "spatial/hest_256px.tsv.gz"), sep="\t", index=False)
    s = pd.DataFrame(summary)
    print("\nper slide\n", s.to_string())
    print("\nmedian by stratum\n", s.groupby("stratum").median(numeric_only=True).round(3).T.to_string())
    print("\ncolumns in each panel: tissue piece | tissue class | distance to tissue edge | distance to tumour (dark near, 0 to 3 mm)")
    for stratum, key, im in rendered:
        name = stratum.replace(" ", "_")
        if im.shape[1] > 3200:
            k = 3200 / im.shape[1]
            im = cv2.resize(im, (3200, max(1, int(im.shape[0] * k))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(OUT, "sheets", f"spatial_{name}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    print("sheets written", len(rendered))


if __name__ == "__main__":
    main()
