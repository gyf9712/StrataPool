#!/usr/bin/env python
"""Pixel audit of every accepted tile, from one low-resolution read of each slide.

Segmenters accept no-data regions: CZI mosaic gaps and reads past the slide edge come back solid
black, and those tiles reach the encoder. Sampling cannot size this, so every tile is measured.
The low-resolution estimate is compared on a subset with the same tile read at encoder resolution.

Writes results/pilot/gate/{arm}_{px}px.tsv.gz, and sheets/gate_<cohort>.png of each band so the
thresholds below, which are drafts, can be judged by eye.
"""
import os
import sys
import warnings

import cv2
import h5py
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from trident.wsi_objects.CZIWSI import CZIWSI
from trident.wsi_objects.WSIFactory import load_wsi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wsidicom_reader import WsiDicomWSI

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "pilot")
GATE = os.path.join(OUT, "gate")
SHEETS = os.path.join(OUT, "sheets")
GRIDS = (("hest", 512), ("hest", 256), ("grandqc", 512), ("hest_artifact", 512), ("hest_penonly", 512))
# Drafts, to be frozen after review.
BLACK_MAX, TISSUE_MIN = 0.05, 0.05
BANDS = (("black", 0.01, 0.05), ("black", 0.05, 0.25), ("black", 0.25, 1.01), ("tissue", 0.0, 0.05), ("tissue", 0.05, 0.10), ("tissue", 0.10, 0.25))


def keep(t):
    return (t.overhang == 0) & (t.black <= BLACK_MAX) & (t.tissue >= TISSUE_MIN)


def open_slide(r):
    kw = dict(name=r.slide_key, lazy_init=False)
    if r.kind == "dicom":
        return WsiDicomWSI(r.path, max_workers=0, **kw)
    if r.kind == "czi":
        return CZIWSI(r.path, max_workers=0, **kw)
    return load_wsi(r.path, **kw)


def coords_of(arm, px, key):
    p = os.path.join(OUT, "coords", f"{arm}_{px}px", "patches", f"{key}_patches.h5")
    if not os.path.exists(p):
        return None, None
    with h5py.File(p, "r") as f:
        return f["coords"][:], float(f["coords"].attrs["patch_size_level0"])


def masks(rgb):
    hi, lo = rgb.max(2), rgb.min(2)
    # Saturation, not brightness: glass differs in brightness between scanners, and pale stain does not reach it.
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    return hi <= 10, lo >= 254, (sat >= 20) & (hi > 10)


def tile_fractions(rgb):
    black, white, tissue = masks(rgb)
    return black.mean(), white.mean(), tissue.mean()


def level_for(wsi, level0_px, per_tile):
    want = level0_px / per_tile
    fit = [i for i, ds in enumerate(wsi.level_downsamples) if ds <= want]
    return fit[-1] if fit else 0


def read_view(wsi, level0_px):
    lev = level_for(wsi, level0_px, 24)
    ds = float(wsi.level_downsamples[lev])
    w, h = int(wsi.width / ds), int(wsi.height / ds)
    return np.asarray(wsi.read_region((0, 0), lev, (w, h), read_as="numpy"))[:, :, :3].copy(), ds


def integral(m):
    return np.pad(m.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def audit(view, ds, xy, lv0):
    """Fraction of each tile's full area in each mask. Area past the slide edge counts in none."""
    ints = [integral(m) for m in masks(view)]
    h, w = view.shape[:2]
    x0 = np.clip((xy[:, 0] / ds).astype(int), 0, w)
    y0 = np.clip((xy[:, 1] / ds).astype(int), 0, h)
    x1 = np.clip(((xy[:, 0] + lv0) / ds).astype(int), 0, w)
    y1 = np.clip(((xy[:, 1] + lv0) / ds).astype(int), 0, h)
    area = max((lv0 / ds) ** 2, 1.0)
    return [(I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]) / area for I in ints]


def read_at_encoder_res(wsi, x, y, lv0):
    lev = level_for(wsi, lv0, 512)
    n = int(round(lv0 / float(wsi.level_downsamples[lev])))
    return np.asarray(wsi.read_region((int(x), int(y)), lev, (n, n), read_as="numpy"))[:, :, :3]


def main():
    os.makedirs(GATE, exist_ok=True)
    os.makedirs(SHEETS, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_columns", 30)
    d = pd.read_csv(os.path.join(ROOT, "manifests/pilot_slides.tsv"), sep="\t")
    tables = {g: [] for g in GRIDS}
    agreement = []
    for r in d.itertuples():
        found = {g: coords_of(*g, r.slide_key) for g in GRIDS}
        found = {g: v for g, v in found.items() if v[0] is not None and len(v[0])}
        if not found:
            continue
        wsi = open_slide(r)
        view, ds = read_view(wsi, min(lv0 for _, lv0 in found.values()))
        for g, (xy, lv0) in found.items():
            black, white, tissue = audit(view, ds, xy, lv0)
            over = np.maximum.reduce([-xy[:, 0], -xy[:, 1], xy[:, 0] + lv0 - wsi.width, xy[:, 1] + lv0 - wsi.height, np.zeros(len(xy))]) / lv0
            t = pd.DataFrame(dict(slide=r.slide_key, stratum=r.stratum, x=xy[:, 0], y=xy[:, 1], black=black.round(4), white=white.round(4), tissue=tissue.round(4), overhang=over.round(4)))
            tables[g].append(t)
            if g == ("hest", 512):
                # Check the estimate where it matters: the blackest tiles plus a random draw.
                rng = np.random.default_rng(0)
                pick = np.unique(np.r_[np.argsort(-black)[:15], rng.choice(len(xy), min(15, len(xy)), replace=False)])
                for i in pick:
                    full = tile_fractions(read_at_encoder_res(wsi, xy[i, 0], xy[i, 1], lv0))
                    agreement.append(dict(stratum=r.stratum, black_low=black[i], black_full=full[0], tissue_low=tissue[i], tissue_full=full[2]))
        wsi.release()
        print("audited", r.slide_key[:40], r.stratum, flush=True)

    for (arm, px), parts in tables.items():
        if not parts:
            continue
        t = pd.concat(parts)
        t.to_csv(os.path.join(GATE, f"{arm}_{px}px.tsv.gz"), sep="\t", index=False)
        s = t.groupby("stratum").agg(
            tiles=("x", "size"), overhang=("overhang", lambda v: (v > 0).mean()), black_gt1=("black", lambda v: (v > 0.01).mean()), black_gt5=("black", lambda v: (v > 0.05).mean()),
            black_gt50=("black", lambda v: (v > 0.5).mean()), white_gt50=("white", lambda v: (v > 0.5).mean()), tissue_lt5=("tissue", lambda v: (v < 0.05).mean()), tissue_lt25=("tissue", lambda v: (v < 0.25).mean()))
        s["dropped"] = t.groupby("stratum").apply(lambda g: 1 - keep(g).mean())
        print(f"\n{arm} {px}px, share of accepted tiles\n" + s.round(4).to_string())

    a = pd.DataFrame(agreement)
    if len(a):
        a["black_err"] = (a.black_low - a.black_full).abs()
        a["tissue_err"] = (a.tissue_low - a.tissue_full).abs()
        print("\nlow-resolution estimate against encoder-resolution read\n" + a.groupby("stratum")[["black_err", "tissue_err"]].agg(["median", "max"]).round(3).to_string())
        flips = ((a.black_low > BLACK_MAX) != (a.black_full > BLACK_MAX)) | ((a.tissue_low < TISSUE_MIN) != (a.tissue_full < TISSUE_MIN))
        print(f"gate decision differs on {int(flips.sum())} of {len(a)} checked tiles")

    # Sheets of each band per cohort, to judge the thresholds.
    if not tables[("hest", 512)]:
        return
    t = pd.concat(tables[("hest", 512)])
    t["cohort"] = t.stratum.str.split().str[0]
    by_key = {r.slide_key: r for r in d.itertuples()}
    CELL, COLS = 110, 12
    for cohort, group in t.groupby("cohort"):
        canvas = Image.new("RGB", (COLS * CELL + 130, len(BANDS) * (CELL + 2)), "white")
        draw = ImageDraw.Draw(canvas)
        rng = np.random.default_rng(0)
        for b, (col, lo, hi) in enumerate(BANDS):
            pool = group[(group[col] >= lo) & (group[col] < hi)]
            draw.text((2, b * (CELL + 2) + 40), f"{col} {lo:.2f}-{hi:.2f}\nn={len(pool)}", fill="black")
            for j, i in enumerate(rng.choice(len(pool), min(COLS, len(pool)), replace=False)):
                row = pool.iloc[i]
                wsi = open_slide(by_key[row.slide])
                _, lv0 = coords_of("hest", 512, row.slide)
                im = read_at_encoder_res(wsi, row.x, row.y, lv0)
                wsi.release()
                canvas.paste(Image.fromarray(cv2.resize(im, (CELL - 2, CELL - 2), interpolation=cv2.INTER_AREA)), (130 + j * CELL, b * (CELL + 2)))
        canvas.save(os.path.join(SHEETS, f"gate_{cohort}.png"))
    print("sheets written")


if __name__ == "__main__":
    main()
