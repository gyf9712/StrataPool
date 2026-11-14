#!/usr/bin/env python
"""Test the physical-scale patch on real slides, one per reader and scanner.

Prints the realized field of view with the patch and with upstream's rounded magnification,
so a patch that silently did nothing would show here. Also measures the offset between a coarser
pyramid level and level 0, which is where coordinate conversion in a reader goes wrong, with an
injected offset as a positive control.
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trident.wsi_objects.WSIFactory import load_wsi
from trident.wsi_objects.CZIWSI import CZIWSI
from wsidicom_reader import WsiDicomWSI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM_BINS = ((0.16, 80), (0.2, 60), (0.3, 40), (0.6, 20), (1.2, 10), (2.4, 5))
d = pd.read_csv(os.path.join(ROOT, "manifests/pilot_slides.tsv"), sep="\t")


def rounded(mpp):
    return next(m for bound, m in UPSTREAM_BINS if mpp < bound)


def open_slide(r):
    if r.kind == "dicom":
        return WsiDicomWSI(r.path, name=r.slide_key, lazy_init=False)
    if r.kind == "czi":
        return CZIWSI(r.path, name=r.slide_key, lazy_init=False)
    return load_wsi(r.path, lazy_init=False)


def realized_um(p, wsi):
    return p.patch_size_level * float(wsi.level_downsamples[p.level]) * wsi.mpp


def centre_of_tissue(wsi):
    th = np.asarray(wsi.get_thumbnail((512, 512)).convert("RGB"))
    sat = cv2.cvtColor(th, cv2.COLOR_RGB2HSV)[:, :, 1]
    ys, xs = np.nonzero(sat > 30)
    i = len(xs) // 2
    return int(xs[i] * wsi.width / th.shape[1]), int(ys[i] * wsi.height / th.shape[0])


failures = 0
rows = []
for stratum in ("TCGA Mirax AA", "TCGA Aperio clean", "CPTAC Tumor tag", "SR386 no black region", "SR1482 metastasis"):
    r = d[d.stratum == stratum].iloc[0]
    wsi = open_slide(r)
    for px, want in ((512, 256.0), (256, 128.0), (224, 112.0)):
        p = wsi.create_patcher(patch_size=px, src_mag=wsi.mag, dst_mag=20, coords_only=True)
        old = wsi.create_patcher(patch_size=px, src_mag=rounded(wsi.mpp), dst_mag=20, coords_only=True)
        got, was = realized_um(p, wsi), realized_um(old, wsi)
        err = abs(got - want) / want
        failures += err > 0.02
        rows.append(dict(stratum=stratum, px=px, mpp=round(wsi.mpp, 4), mag=round(float(wsi.mag), 2), level=p.level, level_px=p.patch_size_level,
                         level0_px=p.patch_size_src, patched_um=round(got, 1), upstream_um=round(was, 1), err=round(err, 4)))
    x, y = centre_of_tissue(wsi)
    side = 4096
    x, y = min(x, wsi.width - side), min(y, wsi.height - side)
    base = np.asarray(wsi.read_region((x, y), 0, (side, side), read_as="numpy"))
    for lev, ds in enumerate(wsi.level_downsamples):
        if lev == 0 or ds > 16:
            continue
        n = int(side / ds)
        coarse = np.asarray(wsi.read_region((x, y), lev, (n, n), read_as="numpy")).astype(np.float32).mean(2)
        small = cv2.resize(base, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32).mean(2)
        (dx, dy), response = cv2.phaseCorrelate(small, coarse, cv2.createHanningWindow((n, n), cv2.CV_32F))
        shift_um = max(abs(dx), abs(dy)) * ds * wsi.mpp
        c = float(np.corrcoef(coarse.ravel(), small.ravel())[0, 1])
        # Fail on an offset larger than a tenth of a CONCH tile; correlation alone also falls with stain and focus.
        print(f"{stratum:24s} level {lev} (x{ds:g}): shift ({dx:+.2f},{dy:+.2f}) px = {shift_um:.1f} um, response {response:.2f}, gray corr {c:.3f}", flush=True)
        failures += shift_um > 25.6
        # Positive control: a known 40 um offset must be detected, or this test could not fail.
        shifted = np.roll(small, int(round(40 / (ds * wsi.mpp))), axis=1)
        (cx, _), _ = cv2.phaseCorrelate(small, shifted, cv2.createHanningWindow((n, n), cv2.CV_32F))
        detected = abs(cx) * ds * wsi.mpp
        print(f"{'':24s} control: injected 40 um, measured {detected:.1f} um", flush=True)
        failures += abs(detected - 40) > 5
    print(f"{stratum:24s} tile mean RGB {base.reshape(-1, 3).mean(0).round(0).tolist()} levels {[float(x) for x in wsi.level_downsamples]}", flush=True)
    wsi.release()
print(pd.DataFrame(rows).to_string())
print("FAILURES", failures)
sys.exit(1 if failures else 0)
