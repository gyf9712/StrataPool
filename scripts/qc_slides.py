#!/usr/bin/env python
"""Per-slide QC: open and decode each slide, measure tissue, blur, stain and nuclear size.

Nuclear size is computed after rescaling by the slide's own mpp, so it tests whether that
mpp is right: a slide whose mpp is off by 2x shows nuclei half or double the expected size.
One JSON per slide under results/qc/slides, so reruns only process what is new.
"""
import argparse
import csv
import glob
import hashlib
import json
import multiprocessing as mp
import os
import traceback
import warnings

import cv2
import numpy as np
from PIL import Image
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import binary_opening, disk, remove_small_objects

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "results", "qc", "slides")
THUMBS = os.path.join(ROOT, "results", "qc", "thumbs")
N_TILES = 12
TILE_UM = 256.0


class OpenSlideReader:
    def __init__(self, path):
        import openslide
        self.s = openslide.OpenSlide(path)
        p = self.s.properties
        self.size = self.s.dimensions
        self.mpp = float(p["openslide.mpp-x"]) if "openslide.mpp-x" in p else None
        self.objective = p.get("openslide.objective-power", "")
        self.levels = [round(float(x), 2) for x in self.s.level_downsamples]

    def thumb(self, px):
        return np.asarray(self.s.get_thumbnail((px, px)).convert("RGB"))

    def read(self, x, y, w, h):
        return np.asarray(self.s.read_region((x, y), 0, (w, h)).convert("RGB"))


class CziReader:
    def __init__(self, path):
        from pylibCZIrw import czi
        self.d = czi.CziReader(path)
        self.box = self.d.total_bounding_rectangle
        self.size = (self.box.w, self.box.h)
        items = self.d.metadata["ImageDocument"]["Metadata"]["Scaling"]["Items"]["Distance"]
        self.mpp = next(float(i["Value"]) * 1e6 for i in items if i["@Id"] == "X")
        self.objective = ""
        self.levels = []

    def _read(self, roi, zoom):
        return self.d.read(roi=roi, zoom=zoom, plane={"C": 0, "Z": 0, "T": 0})[:, :, :3][:, :, ::-1].copy()

    def thumb(self, px):
        return self._read((self.box.x, self.box.y, self.box.w, self.box.h), px / max(self.size))

    def read(self, x, y, w, h):
        return self._read((self.box.x + x, self.box.y + y, w, h), 1.0)


class DicomReader:
    def __init__(self, path):
        from wsidicom import WsiDicom
        self.w = WsiDicom.open(path)
        self.size = (self.w.size.width, self.w.size.height)
        self.mpp = float(self.w.mpp.width)
        self.objective = ""
        self.levels = []

    def thumb(self, px):
        return np.asarray(self.w.read_thumbnail((px, px)).convert("RGB"))

    def read(self, x, y, w, h):
        return np.asarray(self.w.read_region((x, y), 0, (w, h)).convert("RGB"))


def tissue_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    black = val < 40
    t = threshold_otsu(sat[~black]) if (~black).sum() > 100 and sat[~black].max() > sat[~black].min() else 25
    mask = (sat > max(t, 15)) & ~black
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool), black


def pen_fraction(rgb, mask):
    """Blue or green ink: H&E has red at least as strong as green and rarely strong green."""
    r, g, b = [rgb[:, :, i].astype(int) for i in range(3)]
    ink = ((g > r + 15) | (b > r + 40))
    return float((ink & mask).sum() / max(mask.sum(), 1))


def nuclei_um(tile_rgb):
    """Equivalent diameters in um of hematoxylin blobs, on a tile resampled to 0.25 um/px by its mpp."""
    h = rgb2hed(tile_rgb)[:, :, 0]
    if h.max() <= h.min():
        return []
    bw = h > threshold_otsu(h)
    bw = remove_small_objects(binary_opening(bw, disk(2)), 32)
    out = []
    for p in regionprops(label(bw)):
        area_um2 = p.area * 0.0625
        if 8 <= area_um2 <= 200 and p.solidity > 0.88:
            out.append(2 * (area_um2 / np.pi) ** 0.5)
    return out


def process(item):
    cohort, slide_id, path, kind, tag = item
    out_path = os.path.join(OUT, cohort + "__" + hashlib.md5(slide_id.encode()).hexdigest()[:10] + ".json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            if not json.load(f).get("error"):
                return
    warnings.filterwarnings("ignore", category=FutureWarning)
    rec = dict(cohort=cohort, slide_id=slide_id, tag=tag, kind=kind, opened=False, error="")
    try:
        r = {"openslide": OpenSlideReader, "czi": CziReader, "dicom": DicomReader}[kind](path)
        rec.update(opened=True, width=r.size[0], height=r.size[1], mpp=r.mpp, objective=r.objective, levels=r.levels,
                   file_gb=round(sum(os.path.getsize(f) for f in (glob.glob(path + "/*") if os.path.isdir(path) else [path])) / 1e9, 3))
        th = r.thumb(1024)
        rec["thumb_shape"] = list(th.shape[:2])
        Image.fromarray(th).save(os.path.join(THUMBS, cohort + "__" + hashlib.md5(slide_id.encode()).hexdigest()[:10] + ".png"))
        small = cv2.resize(th, (9, 8), interpolation=cv2.INTER_AREA).mean(axis=2)
        rec["dhash"] = "".join("1" if x else "0" for x in (small[:, 1:] > small[:, :-1]).ravel())
        mask, black = tissue_mask(th)
        rec.update(tissue_frac=round(float(mask.mean()), 4), black_frac=round(float(black.mean()), 4), pen_frac=round(pen_fraction(th, mask), 4))
        if r.mpp:
            sx = r.size[0] / th.shape[1]
            rec["tissue_mm2"] = round(float(mask.sum()) * (sx * r.mpp / 1000) ** 2, 2)
        if not r.mpp or not mask.any():
            rec["tiles_read"] = 0
        else:
            side = int(round(TILE_UM / r.mpp))
            ys, xs = np.nonzero(mask)
            rng = np.random.default_rng(int(hashlib.md5(slide_id.encode()).hexdigest()[:8], 16))
            pick = rng.choice(len(xs), min(N_TILES, len(xs)), replace=False)
            sy = r.size[1] / th.shape[0]
            lap, bad, od, diam, white = [], 0, [], [], []
            for i in pick:
                x = int(min(max(xs[i] * sx - side / 2, 0), r.size[0] - side))
                y = int(min(max(ys[i] * sy - side / 2, 0), r.size[1] - side))
                try:
                    t = r.read(x, y, side, side)
                except Exception:
                    bad += 1
                    continue
                t05 = cv2.resize(t, (512, 512), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(t05, cv2.COLOR_RGB2GRAY)
                white.append(float((gray > 220).mean()))
                if white[-1] > 0.7:
                    continue
                lap.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                od.append((-np.log((t05.reshape(-1, 3).astype(float) + 1) / 256)).mean(0).tolist())
                diam += nuclei_um(cv2.resize(t, (1024, 1024), interpolation=cv2.INTER_AREA))
            rec.update(tiles_read=len(pick) - bad, tiles_failed=bad, tiles_tissue=len(lap),
                       laplacian_median=round(float(np.median(lap)), 1) if lap else None,
                       od_rgb=[round(float(x), 3) for x in np.mean(od, axis=0)] if od else None,
                       n_nuclei=len(diam), nuc_diam_p25=round(float(np.percentile(diam, 25)), 2) if diam else None,
                       nuc_diam_median=round(float(np.median(diam)), 2) if diam else None)
    except Exception as e:
        rec["error"] = repr(e)[:300]
        traceback.print_exc()
    with open(out_path + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(out_path + ".tmp", out_path)


def items():
    for f in sorted(glob.glob(os.path.join(RAW, "tcga_coadread/*/*.svs"))):
        yield ("TCGA", os.path.basename(f)[:-4], f, "openslide", os.path.basename(os.path.dirname(f)))
    idc = {}
    with open(os.path.join(ROOT, "manifests/cptac_tissue_tags.tsv")) as t:
        for r in csv.DictReader(t, delimiter="\t"):
            idc[r["SeriesInstanceUID"]] = r["tissue"]
    for d in sorted(glob.glob(os.path.join(RAW, "cptac_coad/*/*"))):
        yield ("CPTAC", os.path.basename(os.path.dirname(d)) + "::" + os.path.basename(d), d, "dicom", idc.get(os.path.basename(d), "unannotated"))
    for f in sorted(glob.glob(os.path.join(RAW, "surgen/*/*.czi"))):
        yield ("SurGen", os.path.basename(f)[:-4], f, "czi", os.path.basename(os.path.dirname(f)).split("_")[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(THUMBS, exist_ok=True)
    todo = list(items())
    if a.limit:
        todo = todo[:a.limit] + [x for x in todo if x[0] == "CPTAC"][:a.limit] + [x for x in todo if x[0] == "SurGen"][:a.limit]
    print("slides", len(todo), flush=True)
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=8) as pool:
        for i, _ in enumerate(pool.imap_unordered(process, todo), 1):
            if i % 50 == 0:
                print("done", i, flush=True)
    print("complete", flush=True)
