#!/usr/bin/env python
"""Pilot slides re-extracted with worker readers against the serial pilot outputs. Same tile coordinates and near-equal features are required."""
import glob
import json
import os

import h5py
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW = os.path.join(ROOT, "data/features/uni2h/own/pilot_check")
OLD = os.path.join(ROOT, "results/pilot")


def read(root, key):
    with h5py.File(os.path.join(root, "features/hest_physical/uni_v2", f"{key}.h5"), "r") as f:
        x = np.squeeze(f["features"][:]).astype(np.float32)
        xy = np.squeeze(f["coords"][:]) if "coords" in f else None
    with h5py.File(os.path.join(root, "coords/hest_256px/patches", f"{key}_patches.h5"), "r") as f:
        c = f["coords"][:]
    return x, xy, c


rows = []
for p in sorted(glob.glob(os.path.join(NEW, "features/hest_physical/uni_v2", "*.h5"))):
    key = os.path.basename(p)[:-3]
    a, _, ca = read(NEW, key)
    b, _, cb = read(OLD, key)
    same = ca.shape == cb.shape and (ca == cb).all()
    d = np.abs(a - b).max() if a.shape == b.shape else np.nan
    cos = ((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).min() if a.shape == b.shape else np.nan
    rows.append(dict(cohort="SR386" if key.startswith("SR386") else "CPTAC", tiles_new=len(ca), tiles_old=len(cb), coords_same=same, max_abs=d, min_cos=cos, dim=a.shape[1]))
r = pd.DataFrame(rows)
print(r.round(6).to_string())
steps = pd.DataFrame([json.loads(l) for f in glob.glob(os.path.join(NEW, "run_log_*.jsonl")) for l in open(f)])
print("failed steps", int((~steps.ok).sum()))
print(steps.groupby(["stratum", "step"]).seconds.describe()[["count", "mean", "max"]].round(1).to_string())
print("PASS" if len(r) and r.coords_same.all() and r.min_cos.min() > 0.9999 and steps.ok.all() else "FAIL")
