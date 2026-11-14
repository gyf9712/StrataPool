#!/usr/bin/env python
"""Task-level SR386 AUC for the transfer arms, encoder mean (descriptive, from the saved scores). Compute node only."""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402

ENCS, NS = mb.ENCS, (50, 100)
ARMS = ("A_mean", "B_stratified", "C_rna_scores", "C_axes", "C_intrinsic")
sc = pickle.load(open(os.path.join(mb.MB, "scores", "rna_transfer_sr386_v2.pkl"), "rb"))
arms = [f"{e}|{a}" for e in ENCS for a in ARMS]
te_of, _, _ = r1.context("sr386")
rows = []
for t in sorted({t for (_, t) in te_of}):
    est = r1.crossed("sr386", sc, arms, NS, tasks={t}).estimate()
    for n in NS:
        rows.append(dict(task=t, n=n, **{a: float(np.mean([est[(f"{e}|{a}", n)] for e in ENCS])) for a in ARMS}))
d = pd.DataFrame(rows)
d["Cint-B"], d["Cint-A"] = d.C_intrinsic - d.B_stratified, d.C_intrinsic - d.A_mean
pd.set_option("display.width", 200)
print(d.round(3).to_string(index=False))
d.to_csv(os.path.join(mb.ROOT, "results/rna_programs/sr386_transfer_tasks.csv"), index=False, float_format="%.4f")
