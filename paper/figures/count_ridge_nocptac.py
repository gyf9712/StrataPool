#!/usr/bin/env python
"""Ridge-readout count of study_scale.py, split by whether the score file or record concerns CPTAC (counts only)."""
import glob
import os
import pickle
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402

files = []
for pat in ("readout_*.pkl", "review_r1_*.pkl", "review_r2_*.pkl", "review_r2_ext_*.pkl", "composition_*.pkl", "composition2_*.pkl"):
    files += glob.glob(os.path.join(mb.MB, "scores", pat))
files += glob.glob(os.path.join(mb.MB, "scores", "mil_ext2", "ridge_*.pkl"))
tot, cp = 0, 0
per = Counter()
for p in sorted(files):
    with open(p, "rb") as f:
        obj = pickle.load(f)
    n = len(obj)
    name = os.path.basename(p)
    in_name = "cptac" in name.lower()
    k = 0
    if not in_name and isinstance(obj, (list, tuple)):
        k = sum(1 for r in obj if isinstance(r, dict) and "cptac" in str(r.get("setting", r.get("cohort", ""))).lower())
    c = n if in_name else k
    tot += n
    cp += c
    per[name] = (n, c)
for k, v in per.items():
    print(f"{k:60s} {v[0]:8d} cptac {v[1]:8d}")
print(f"TOTAL {tot}  CPTAC {cp}  WITHOUT_CPTAC {tot - cp}", flush=True)
