#!/usr/bin/env python
"""Pilot: segmentation arms, physical-scale tiling and feature extraction on the 40 pilot slides.

Calls TRIDENT's per-slide API rather than its batch runner, because CPTAC series are directories
read through wsidicom. Every step of every slide is logged to run_log.jsonl with timing, so a
failure is a record and never a missing file. Reruns skip outputs that already exist.

DICOM and CZI read with max_workers=0: DataLoader workers forked from an open reader would share
one file offset, and a wrong read would look like valid pixels.
"""
import argparse
import json
import os
import sys
import time
import traceback
import warnings

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from trident.patch_encoder_models.load import encoder_factory as patch_factory
from trident.segmentation_models.load import segmentation_model_factory
from trident.slide_encoder_models.load import encoder_factory as slide_factory
from trident.wsi_objects.CZIWSI import CZIWSI
from trident.wsi_objects.WSIFactory import load_wsi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wsidicom_reader import WsiDicomWSI

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "pilot")
TITAN_REPO = "MahmoodLab/TITAN"
ROUNDED_BINS = ((0.16, 80), (0.2, 60), (0.3, 40), (0.6, 20), (1.2, 10), (2.4, 5))
SEG_ARMS = {"hest": ("hest", None), "grandqc": ("grandqc", None), "hest_artifact": ("hest", "artifact"), "hest_penonly": ("hest", "pen")}
log_path = os.path.join(OUT, "run_log.jsonl")


def log(**kw):
    with open(log_path, "a") as f:
        f.write(json.dumps(kw) + "\n")


def open_slide(r, tissue_seg_path=None):
    kw = dict(name=r.slide_key, lazy_init=False, tissue_seg_path=tissue_seg_path)
    if r.kind == "dicom":
        wsi = WsiDicomWSI(r.path, max_workers=0, **kw)
    elif r.kind == "czi":
        wsi = CZIWSI(r.path, max_workers=0, **kw)
    else:
        wsi = load_wsi(r.path, **kw)
    # TRIDENT cuts a given name at its last dot as if it were an extension, so slide keys holding
    # dots (TCGA UUIDs, CPTAC series UIDs) would lose text and could collide. Set it back.
    wsi.name = r.slide_key
    return wsi


def step(r, name, fn):
    t0 = time.time()
    try:
        out = fn()
        log(slide=r.slide_key, stratum=r.stratum, step=name, ok=True, seconds=round(time.time() - t0, 1))
        return out
    except Exception as e:
        log(slide=r.slide_key, stratum=r.stratum, step=name, ok=False, seconds=round(time.time() - t0, 1), error=repr(e)[:400])
        traceback.print_exc()
        return None


def seg_path(arm, r):
    return os.path.join(OUT, f"seg_{arm}", "contours_geojson", f"{r.slide_key}.geojson")


def segment(arm, r, models, device):
    dest = seg_path(arm, r)
    if os.path.exists(dest):
        return
    tissue, remover = SEG_ARMS[arm]
    job = os.path.join(OUT, f"seg_{arm}")
    wsi = open_slide(r)
    wsi.segment_tissue(models[tissue], target_mag=models[tissue].target_mag, holes_are_tissue=True, job_dir=job, device=device, batch_size=16)
    if remover:
        wsi.segment_tissue(models[remover], target_mag=models[remover].target_mag, holes_are_tissue=False, job_dir=job, device=device, batch_size=16)
    wsi.release()


def tile(arm, r, px, rounded=False):
    """Coordinates at 20x-equivalent. rounded=True reproduces upstream's rounded magnification."""
    name = f"{arm}_{px}px" + ("_rounded" if rounded else "")
    save = os.path.join(OUT, "coords", name)
    out = os.path.join(save, "patches", f"{r.slide_key}_patches.h5")
    if os.path.exists(out):
        return out
    wsi = open_slide(r, tissue_seg_path=seg_path(arm, r))
    if rounded:
        wsi.mag = next(m for bound, m in ROUNDED_BINS if wsi.mpp < bound)
    out = wsi.extract_tissue_coords(target_mag=20, patch_size=px, save_coords=save, overlap=0, min_tissue_proportion=0.0)
    wsi.release()
    return out


def features(r, enc, enc_name, coords, tag, device):
    save = os.path.join(OUT, "features", tag, enc_name)
    out = os.path.join(save, f"{r.slide_key}.h5")
    if os.path.exists(out):
        return out
    wsi = open_slide(r)
    out = wsi.extract_patch_features(patch_encoder=enc, coords_path=coords, save_features=save, device=device, saveas="h5", batch_limit=256)
    wsi.release()
    return out


def slide_features(r, enc, enc_name, patch_h5, device):
    save = os.path.join(OUT, "slide_features", enc_name)
    if os.path.exists(os.path.join(save, f"{r.slide_key}.h5")):
        return
    wsi = open_slide(r)
    wsi.extract_slide_features(patch_features_path=patch_h5, slide_encoder=enc, save_features=save, device=device)
    wsi.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = "cuda:0"
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    d = pd.read_csv(os.path.join(ROOT, "manifests/pilot_slides.tsv"), sep="\t")
    missing = [p for p in d.path if not os.path.exists(p)]
    if missing:
        sys.exit(f"pilot slides not on disk: {missing}")
    if a.limit:
        d = d.groupby("stratum").head(a.limit)
    models = {"hest": segmentation_model_factory("hest"), "grandqc": segmentation_model_factory("grandqc"),
              "artifact": segmentation_model_factory("grandqc_artifact", remove_penmarks_only=False),
              "pen": segmentation_model_factory("grandqc_artifact", remove_penmarks_only=True)}
    conch_path = hf_hub_download(TITAN_REPO, "conch_v1_5_pytorch_model.bin")
    conch = patch_factory("conch_v15", weights_path=conch_path).to(device).eval()
    uni = patch_factory("uni_v2").to(device).eval()
    titan = slide_factory("titan").to(device).eval()
    feather = slide_factory("feather").to(device).eval()

    # Scale and repeat arms use one slide per stratum, enough to measure the effect sizes.
    first = set(d.groupby("stratum").head(1).slide_key)
    for r in d.itertuples():
        print("slide", r.slide_key, r.stratum, flush=True)
        for arm in SEG_ARMS:
            step(r, f"seg_{arm}", lambda: segment(arm, r, models, device))
            step(r, f"coords_{arm}_512", lambda: tile(arm, r, 512))
        c512 = step(r, "coords_hest_512", lambda: tile("hest", r, 512))
        c256 = step(r, "coords_hest_256", lambda: tile("hest", r, 256))
        if c512:
            h5 = step(r, "feat_conch_v15", lambda: features(r, conch, "conch_v15", c512, "hest_physical", device))
            if h5:
                step(r, "slide_titan", lambda: slide_features(r, titan, "titan", h5, device))
                step(r, "slide_feather", lambda: slide_features(r, feather, "feather", h5, device))
        if c256:
            step(r, "feat_uni_v2", lambda: features(r, uni, "uni_v2", c256, "hest_physical", device))
        if r.slide_key in first and c512:
            step(r, "feat_conch_repeat", lambda: features(r, conch, "conch_v15", c512, "hest_repeat", device))
            cr = step(r, "coords_hest_512_rounded", lambda: tile("hest", r, 512, rounded=True))
            if cr:
                step(r, "feat_conch_rounded", lambda: features(r, conch, "conch_v15", cr, "hest_rounded", device))
    print("complete", flush=True)


if __name__ == "__main__":
    main()
