#!/usr/bin/env python
"""CONCH v1.5 tile features for a label-free sample of TCGA-CRC patients, for the idea pilots only.

One slide per patient, in random order within sites, so a job stopped by its time limit still leaves
an unbiased sample. Excludes slides without mpp, near-blank slides and site DM, whose heavy ink is a
known shortcut. Output is results/idea_pilot/, separate from the G0 pilot. Not a final extraction.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import pilot_extract as px

OUT = os.path.join(ROOT, "results", "idea_pilot")
SEED = 20261103
os.makedirs(OUT, exist_ok=True)
px.OUT = OUT
px.log_path = os.path.join(OUT, "run_log.jsonl")

q = pd.read_csv(os.path.join(ROOT, "results/qc/slide_qc.tsv"), sep="\t")
t = q[(q.cohort == "TCGA") & q.mpp.notna() & (q.tissue_mm2 >= 10) & (q.tss != "DM")].copy()
t["case"] = t.slide_id.str[:12]
t = t.sample(frac=1, random_state=SEED).drop_duplicates("case")
# Round-robin across sites in proportion to size, so any prefix has about the same site mix.
t["rank"] = t.groupby("tss").cumcount() / t.groupby("tss").tss.transform("size")
t = t.sort_values("rank")
t["path"] = [os.path.join(ROOT, "data/raw/tcga_coadread", r.tag, r.slide_id + ".svs") for r in t.itertuples()]
t["slide_key"] = t.slide_id
t["stratum"] = t.tss
t["kind"] = "openslide"
t[["slide_id", "case", "tag", "tss", "group", "path", "slide_key"]].to_csv(os.path.join(OUT, "slides.tsv"), sep="\t", index=False)
print("candidates", len(t), "sites", t.tss.nunique(), flush=True)

device = "cuda:0"
models = {"hest": px.segmentation_model_factory("hest")}
conch = px.patch_factory("conch_v15", weights_path=hf_hub_download(px.TITAN_REPO, "conch_v1_5_pytorch_model.bin")).to(device).eval()
for i, r in enumerate(t.itertuples()):
    print(i, r.slide_key[:30], flush=True)
    px.step(r, "seg_hest", lambda: px.segment("hest", r, models, device))
    coords = px.step(r, "coords_hest_512", lambda: px.tile("hest", r, 512))
    if coords:
        px.step(r, "feat_conch_v15", lambda: px.features(r, conch, "conch_v15", coords, "hest_physical", device))
