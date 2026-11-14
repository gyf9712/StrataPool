#!/usr/bin/env python
"""Read pixel size from sample slides of each cohort and report the true tile field of view.

Writes docs/SLIDE_PROBE.tsv. lv0_px_for_0.5mpp is the level-0 tile width that a
256 px tile at 0.5 um/px needs; tile_um_if_mag_rounded is the field of view when
magnification is rounded to the nearest standard value, as TRIDENT's _fetch_magnification does.
"""
import csv
import glob
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def rounded_mag(mpp):
    for bound, mag in ((0.16, 80), (0.2, 60), (0.3, 40), (0.6, 20), (1.2, 10), (2.4, 5)):
        if mpp < bound:
            return mag
    return None


def read_openslide(path):
    import openslide
    s = openslide.OpenSlide(path)
    p = s.properties
    w, h = s.dimensions
    s.read_region((w // 2, h // 2), 0, (256, 256)).convert("RGB")
    return float(p[openslide.PROPERTY_NAME_MPP_X]), w, h, p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, "")


def read_czi(path):
    from pylibCZIrw import czi
    with czi.open_czi(path) as d:
        items = d.metadata["ImageDocument"]["Metadata"]["Scaling"]["Items"]["Distance"]
        mpp = next(float(i["Value"]) * 1e6 for i in items if i["@Id"] == "X")
        box = d.total_bounding_rectangle
        d.read(roi=(box.x + box.w // 2, box.y + box.h // 2, 256, 256), plane={"C": 0, "Z": 0, "T": 0}, zoom=1.0)
        return mpp, box.w, box.h, ""


def largest_dcm(series_dir):
    return max(glob.glob(os.path.join(series_dir, "*.dcm")), key=os.path.getsize)


COHORTS = [
    ("TCGA-COAD", glob.glob(os.path.join(RAW, "tcga_coadread/TCGA-COAD/*.svs"))[:N], read_openslide),
    ("TCGA-READ", glob.glob(os.path.join(RAW, "tcga_coadread/TCGA-READ/*.svs"))[:N], read_openslide),
    ("CPTAC-COAD", [largest_dcm(d) for d in glob.glob(os.path.join(RAW, "cptac_coad/*/*"))[:N]], read_openslide),
    ("SurGen-SR386", glob.glob(os.path.join(RAW, "surgen/SR386_WSIs/*.czi"))[:N], read_czi),
    ("SurGen-SR1482", glob.glob(os.path.join(RAW, "surgen/SR1482_WSIs/*.czi"))[:N], read_czi),
]
out = os.path.join(ROOT, "docs", "SLIDE_PROBE.tsv")
cols = ["cohort", "slide", "mpp", "width", "height", "objective", "lv0_px_for_0.5mpp", "rounded_mag", "tile_um_if_mag_rounded", "error"]
with open(out, "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(cols)
    for name, paths, reader in COHORTS:
        if not paths:
            w.writerow([name, "", "", "", "", "", "", "", "", "no slides on disk yet"])
        for p in paths:
            try:
                mpp, width, height, obj = reader(p)
                mag = rounded_mag(mpp)
                row = [name, os.path.basename(p), round(mpp, 4), width, height, obj, round(256 * 0.5 / mpp),
                       mag, round(256 * mag / 20 * mpp, 1) if mag else "", ""]
            except Exception as e:
                traceback.print_exc()
                row = [name, os.path.basename(p), "", "", "", "", "", "", "", repr(e)[:200]]
            w.writerow(row)
            print(*row, sep="\t", flush=True)
