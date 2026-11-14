"""AA and AG nuclei do not land on dark pixels at level 0. Find the coordinate scale by matching nucleus density to the slide thumbnail."""
import glob
import os

import h5py
import numpy as np
import openslide
import pandas as pd

ROOT = os.path.expanduser("~/crc_wsi_repr")
CELL = os.path.join(ROOT, "data/features/hovernet")
SCALES = (0.5, 1.0, 1.5, 2.0, 2.15, 2.5, 3.0, 4.0)
DOWN = 64
HALF = 8
rng = np.random.default_rng(20261103)
cat = pd.read_csv(os.path.join(ROOT, "idea-stage/catalog/crc_hovernet_h5ad.tsv"), sep="\t")
have = {n.replace(".h5ad.gz", "") for n in os.listdir(CELL)}
cat = cat[cat.fnsansext.isin(have)]
for r in cat.itertuples():
    wsi = glob.glob(os.path.join(ROOT, "data/raw/tcga_coadread/*", r.fnsansext + ".svs"))
    if not wsi:
        continue
    with h5py.File(os.path.join(CELL, r.fnsansext + ".h5ad.gz"), "r") as h:
        xy, box = h["obsm/spatial"][:], h["uns/spatial/HoVer_Net/bbox"][:]
    s = openslide.OpenSlide(wsi[0])
    W, H = s.dimensions
    props = s.properties
    th = np.asarray(s.get_thumbnail((W // DOWN, H // DOWN)).convert("L"), dtype=float)
    # Thumbnails of sparse slides have black no-data areas, so tissue is neither white nor pure black.
    tissue = ((th < 215) & (th > 10)).astype(float)
    h_, w_ = tissue.shape
    print(f"\nsite {r.fnsansext[5:7]} level0 {W}x{H} objective {props.get('openslide.objective-power')} mpp {props.get('openslide.mpp-x')} vendor {props.get('openslide.vendor')} tissue share {tissue.mean():.3f}")
    print(f"  xy max {xy.max(0).round(0).tolist()} min {xy.min(0).round(0).tolist()} ratio to level0 {round(xy[:, 0].max() / W, 3)} {round(xy[:, 1].max() / H, 3)} nuclei {len(xy)}")
    best = []
    for sc in SCALES:
        px = (xy / sc / (W / w_)).astype(int)
        m = (px[:, 0] >= 0) & (px[:, 0] < w_) & (px[:, 1] >= 0) & (px[:, 1] < h_)
        dens = np.zeros((h_, w_))
        np.add.at(dens, (px[m, 1], px[m, 0]), 1)
        c = np.corrcoef((dens > 0).ravel(), tissue.ravel())[0, 1]
        on = tissue[px[m, 1], px[m, 0]].mean() if m.any() else float("nan")
        idx = rng.choice(np.where(m)[0], min(400, m.sum()), replace=False) if m.any() else []
        g = [np.asarray(s.read_region((int(xy[j, 0] / sc) - HALF, int(xy[j, 1] / sc) - HALF), 0, (2 * HALF, 2 * HALF)).convert("L"), dtype=float).mean() for j in idx]
        best.append((round(float(c), 3), sc))
        print(f"  scale {sc:4.2f}: in frame {m.mean():.3f}, occupied-bin corr with tissue {c:.3f}, nuclei on tissue {on:.3f}, gray at nucleus p50 {np.median(g) if len(g) else float('nan'):.0f}, share gray in 10-215 {np.mean((np.array(g) > 10) & (np.array(g) < 215)) if len(g) else float('nan'):.3f}")
    print("  best", max(best), "box side px", np.median(np.abs(box[:, 1] - box[:, 0]), axis=0).tolist(), flush=True)
    s.close()
