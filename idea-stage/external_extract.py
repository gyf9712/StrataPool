#!/usr/bin/env python
"""UNI2-h tile features for external validation: SR386 and the CPTAC patients with molecular data. Protocol: EXTERNAL_PROTOCOL.md.

Same recipe as the pilot: HEST tissue, 256 px at 20x by physical scale, no overlap. Uses no labels. Slides go to shards by a hash of
their key, so a rerun after more SurGen files arrive keeps each slide in its shard, and finished outputs are skipped. Readers reopen in
each DataLoader worker; PILOT_DIAG.txt found no mismatched tile against serial reads. EXT_ONLY_PILOT=1 runs just the pilot slides into a
separate folder, for external_check.py to compare against results/pilot.
"""
import argparse
import hashlib
import os
import sys

import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import pilot_extract as px
from wsidicom_reader import ForkSafeCZIWSI, WsiDicomWSI

WORKERS = 8
OWN = os.path.join(ROOT, "data/features/uni2h/own")


def slides(cohort):
    if cohort == "cptac":
        c = pd.read_csv(os.path.join(ROOT, "manifests/cptac_slide_crosswalk.tsv"), sep="\t")
        c = c[c.molecular]
        return pd.DataFrame(dict(slide_key=c.PatientID + "__" + c.SeriesInstanceUID, stratum="CPTAC", kind="dicom", path=[os.path.join(ROOT, "data/raw/cptac_coad", p, s) for p, s in zip(c.PatientID, c.SeriesInstanceUID)]))
    s = pd.read_csv(os.path.join(ROOT, "manifests/surgen_czi_sized.tsv"), sep="\t")
    s = s[s.rel_path.str.startswith("SR386_WSIs/")].copy()
    s["path"] = [os.path.join(ROOT, "data/raw/surgen", p) for p in s.rel_path]
    # The sized manifest is the only safe check: the downloader once logged a truncated file as complete.
    on_disk = [os.path.exists(p) and os.path.getsize(p) == n for p, n in zip(s.path, s["size"])]
    print("SR386 in manifest", len(s), "complete on disk", sum(on_disk), flush=True)
    s = s[on_disk]
    return pd.DataFrame(dict(slide_key=[os.path.basename(p)[:-4] for p in s.path], stratum="SR386", kind="czi", path=s.path.values))


def open_slide(r, tissue_seg_path=None):
    kw = dict(name=r.slide_key, lazy_init=False, tissue_seg_path=tissue_seg_path)
    if r.kind == "dicom":
        wsi = WsiDicomWSI(r.path, max_workers=WORKERS, **kw)
    else:
        wsi = ForkSafeCZIWSI(r.path, max_workers=WORKERS, **kw)
    wsi.name = r.slide_key
    return wsi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["cptac", "sr386"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    t = slides(a.cohort)
    out = OWN
    if os.environ.get("EXT_ONLY_PILOT"):
        pilot = pd.read_csv(os.path.join(ROOT, "manifests/pilot_slides.tsv"), sep="\t")
        t = t[t.slide_key.isin(pilot.slide_key)]
        out = os.path.join(OWN, "pilot_check")
    os.makedirs(out, exist_ok=True)
    px.OUT, px.open_slide = out, open_slide
    px.log_path = os.path.join(out, f"run_log_{a.cohort}_{a.shard}.jsonl")
    keep = [int(hashlib.md5(k.encode()).hexdigest(), 16) % a.shards == a.shard for k in t.slide_key]
    t = t[keep]
    print(a.cohort, "shard", a.shard, "of", a.shards, "slides", len(t), flush=True)
    device = "cuda:0"
    print("GPU", torch.cuda.get_device_name(0), flush=True)
    models = {"hest": px.segmentation_model_factory("hest")}
    uni = px.patch_factory("uni_v2").to(device).eval()
    for i, r in enumerate(t.itertuples()):
        print(i, r.slide_key[:40], flush=True)
        px.step(r, "seg_hest", lambda: px.segment("hest", r, models, device))
        coords = px.step(r, "coords_hest_256", lambda: px.tile("hest", r, 256))
        if coords:
            px.step(r, "feat_uni_v2", lambda: px.features(r, uni, "uni_v2", coords, "hest_physical", device))
    print("complete", flush=True)


if __name__ == "__main__":
    main()
