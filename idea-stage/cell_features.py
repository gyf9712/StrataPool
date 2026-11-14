#!/usr/bin/env python
"""Slide-level cell features from public HoVer-Net nuclei, written before any task result was seen.

C1 composition and morphology: type shares, densities and nuclear box area per type.
C2 adds space: neighbour enrichment within 20 and 40 um, nearest-distance summaries, and spread across 256 um bins.
Tissue area is the count of occupied 64 um bins, so it depends on segmentation like everything else here.

Checked against the slides (idea-stage/_cell_register.py, _cell_scale.py). obsm/spatial lies on nuclei; the bbox position does not, because
tile-local x and y are swapped in it, and the stored intensities were read at that wrong position, so they are not used and box sizes are.
Slides tagged 20x with mpp 0.2325 (AA and AG) have coordinates at twice level 0, so HoVer-Net saw them upsampled two-fold.
Writes data/features/hovernet/cell_features.tsv.
"""
import os
import sys

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELL = os.path.join(ROOT, "data/features/hovernet")
RADII = (20.0, 40.0)
SAMPLE = 200_000
SEED = 20261103


def read(path):
    # Named .h5ad.gz but plain HDF5.
    with h5py.File(path, "r") as h:
        cats = [c.decode() if isinstance(c, bytes) else str(c) for c in h["obs/type/categories"][:]]
        return dict(cats=cats, code=h["obs/type/codes"][:], xy=h["obsm/spatial"][:], box=h["uns/spatial/HoVer_Net/bbox"][:])


def safe(name):
    return name.replace(" ", "_").replace("/", "_")


def features(path, mpp, scale, width, height):
    d = read(path)
    keep = d["code"] >= 0
    # Coordinates and box sizes in the file are at `scale` times level 0.
    frame = ((d["xy"][:, 0] / scale <= width) & (d["xy"][:, 1] / scale <= height)).mean()
    um = mpp / scale
    xy = d["xy"][keep] * um
    code = d["code"][keep]
    types = [safe(c) for c in d["cats"]]
    k = len(types)
    w = (d["box"][keep][:, 1] - d["box"][keep][:, 0]).astype(float)
    area = np.abs(w[:, 0] * w[:, 1]) * um ** 2
    tissue = len(np.unique((xy // 64).astype(np.int64), axis=0)) * (0.064 ** 2)
    out = dict(scale=scale, frame_share=frame, nuclei=len(code), tissue_mm2=tissue, c1_density_all=np.log1p(len(code) / max(tissue, 1e-6)))
    shares = np.bincount(code, minlength=k) / max(len(code), 1)
    for i, t in enumerate(types):
        m = code == i
        out[f"c1_share_{t}"] = shares[i]
        out[f"c1_logdensity_{t}"] = np.log1p(m.sum() / max(tissue, 1e-6))
        out[f"c1_area_{t}"] = np.median(area[m]) if m.any() else np.nan
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(code), min(SAMPLE, len(code)), replace=False)
    tree = cKDTree(xy)
    for r in RADII:
        pairs = tree.query_ball_point(xy[idx], r, return_length=False, workers=1)
        mat = np.zeros((k, k))
        for i, nb in zip(idx, pairs):
            if len(nb) > 1:
                mat[code[i]] += np.bincount(code[nb], minlength=k)
                mat[code[i], code[i]] -= 1
        total = mat.sum(1, keepdims=True)
        prob = np.divide(mat, total, out=np.zeros_like(mat), where=total > 0)
        for a in range(k):
            for b in range(a, k):
                # Enrichment over what the type shares predict, symmetrised and logged.
                e = 0.5 * (prob[a, b] / max(shares[b], 1e-6) + prob[b, a] / max(shares[a], 1e-6))
                out[f"c2_enrich{int(r)}_{types[a]}_{types[b]}"] = np.log1p(e)
    for a in range(k):
        ma = code == a
        if not ma.any():
            continue
        ta = cKDTree(xy[ma])
        for b in range(k):
            mb = np.where(code == b)[0]
            if a == b or not len(mb):
                continue
            pick = mb if len(mb) <= 50_000 else rng.choice(mb, 50_000, replace=False)
            dist, _ = ta.query(xy[pick], k=1, workers=1)
            out[f"c2_dist_{types[b]}_to_{types[a]}"] = np.log1p(np.median(dist))
    bins = (xy // 256).astype(np.int64)
    _, inv = np.unique(bins, axis=0, return_inverse=True)
    inv = inv.ravel()
    counts = np.bincount(inv)
    good = counts >= 20
    for i, t in enumerate(types):
        share = np.bincount(inv[code == i], minlength=len(counts)) / np.maximum(counts, 1)
        out[f"c2_binspread_{t}"] = share[good].std() if good.any() else np.nan
        out[f"c2_bintail_{t}"] = np.quantile(share[good], 0.9) if good.any() else np.nan
    return out


def one(name, mpp, scale, width, height):
    slide = name.replace(".h5ad.gz", "").replace(".h5ad", "")
    try:
        return dict(slide=slide, **features(os.path.join(CELL, name), mpp, scale, width, height))
    except Exception as e:
        print("failed", slide[:30], repr(e)[:160], flush=True)
        return None


def main():
    q = pd.read_csv(os.path.join(ROOT, "results/qc/slide_qc.tsv"), sep="\t")
    q = q[q.cohort == "TCGA"].assign(key=lambda d: d.slide_id.str.upper()).drop_duplicates("key").set_index("key")
    names = [n for n in sorted(os.listdir(CELL)) if n.endswith((".h5ad.gz", ".h5ad"))]
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    jobs = []
    missing = 0
    for n in names[:limit or None]:
        key = n.replace(".h5ad.gz", "").replace(".h5ad", "").upper()
        if key not in q.index or pd.isna(q.loc[key, "mpp"]):
            missing += 1
            continue
        r = q.loc[key]
        jobs.append((n, float(r.mpp), 2.0 if r.objective == 20 else 1.0, float(r.width), float(r.height)))
    print("slides", len(jobs), "no slide QC or mpp", missing, flush=True)
    rows = Parallel(n_jobs=int(os.environ.get("LSB_DJOB_NUMPROC", 4)))(delayed(one)(*j) for j in jobs)
    t = pd.DataFrame([r for r in rows if r])
    t.to_csv(os.path.join(CELL, "cell_features.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print("slides done", len(t), "columns", t.shape[1], "c1", sum(c.startswith("c1_") for c in t.columns), "c2", sum(c.startswith("c2_") for c in t.columns))
    print(t[["frame_share", "nuclei", "tissue_mm2"] + [c for c in t.columns if c.startswith("c1_share")]].describe().round(3).T.to_string())
    t["per_mm2"] = t.nuclei / t.tissue_mm2
    print("by coordinate scale, medians\n" + t.groupby("scale")[["frame_share", "nuclei", "tissue_mm2", "per_mm2"] + [c for c in t.columns if c.startswith(("c1_share", "c1_area"))]].median().round(3).T.to_string())
    print("slides by scale", t.scale.value_counts().to_dict(), "frame share below 0.99", int((t.frame_share < 0.99).sum()))
    print("share of NaN by column, top 12\n", t.isna().mean().sort_values(ascending=False).head(12).round(3).to_string())


if __name__ == "__main__":
    main()
