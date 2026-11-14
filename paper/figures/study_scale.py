#!/usr/bin/env python
"""Study-scale counts and per-fit cost for Fig. 1c and Fig. 2c (compute node only). Counts come from the saved score files.

Writes results/figures/study_scale.json:
  cohorts      patients per cohort with any core-task label, tasks per cohort
  mil_models   trained MIL models (one per draw and encoder), by method; ABMIL extra repeats and tissue-informed ABMIL included
  ridge_fits   fitted ridge readouts in the analyses reported (one per arm, encoder and draw)
  seconds      median wall-clock seconds per fitted model: MIL from training records (GPU), ridge readout timed here (CPU),
               main readout on TCGA, n = 100, kernel built once per fold as in the analyses
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402

OUT = os.path.join(mb.ROOT, "results/figures/study_scale.json")


def records(p):
    out = []
    with open(p, "rb") as f:
        while True:
            try:
                out.append(pickle.load(f))
            except (EOFError, pickle.UnpicklingError):
                break
    return out


def main():
    res = {"cohorts": {}, "mil_models": {}, "seconds": {}}
    for c in ("tcga", "sr386", "cptac"):
        _, Y, _ = mb.setup(c)
        res["cohorts"][c] = dict(patients=int(Y.notna().any(axis=1).sum()), tasks=int(Y.shape[1]))
    # MIL models: benchmark (four methods), extra ABMIL repeats, tissue-informed ABMIL
    secs = {}
    for p in glob.glob(os.path.join(mb.MB, "scores", "mil", "*.pkl")):
        m = os.path.basename(p)[:-4].split("__")[-1]
        rs = [r for r in records(p) if r.get("s") is not None]
        res["mil_models"][m] = res["mil_models"].get(m, 0) + len(rs)
        secs.setdefault(m, []).extend(r["seconds"] for r in rs if "seconds" in r)
    for sub, tag in (("mil_ext", "ABMIL (extra repeats)"), ("mil_ext2", "ABMIL (extra repeats)")):
        for p in glob.glob(os.path.join(mb.MB, "scores", sub, "*.pkl")):
            if "ridge_" in os.path.basename(p):
                continue
            arm = os.path.basename(p)[:-4].split("__")[-1]
            key = "Tissue-informed ABMIL (extra repeats)" if arm == "ABMIL_T" else tag
            rs = [r for r in records(p) if r.get("s") is not None]
            res["mil_models"][key] = res["mil_models"].get(key, 0) + len(rs)
    import supervised_mil as sm
    n_t, s_t = 0, []
    for p in glob.glob(os.path.join(sm.OUT, "*.pkl")):
        rs = [r for r in records(p) if r.get("s") is not None]
        n_t += len(rs)
        s_t += [r["seconds"] for r in rs if "seconds" in r]
    res["mil_models"]["Tissue-informed ABMIL"] = n_t
    secs["ABMIL_T"] = s_t
    res["mil_models_total"] = int(sum(res["mil_models"].values()))
    res["seconds"]["mil_median"] = {m: float(np.median(v)) for m, v in secs.items() if v}
    # ridge fits in the reported analyses
    n_r = 0
    for pat in ("readout_*.pkl", "review_r1_*.pkl", "review_r2_*.pkl", "review_r2_ext_*.pkl", "composition_*.pkl", "composition2_*.pkl"):
        for p in glob.glob(os.path.join(mb.MB, "scores", pat)):
            with open(p, "rb") as f:
                n_r += len(pickle.load(f))
    for p in glob.glob(os.path.join(mb.MB, "scores", "mil_ext2", "ridge_*.pkl")):
        with open(p, "rb") as f:
            n_r += len(pickle.load(f))
    res["ridge_fits"] = n_r
    # time the main readout: TCGA, UNI2-h-free timing on Prov-GigaPath, n = 100
    plan = [d for d in mb.load_plan("tcga") if d["idx"] is not None and d["n"] == 100]
    _, Y, folds = mb.setup("tcga")
    names = mb.names_of("tcga")
    E, C, _, _ = r1.native("gigapath", "tcga", names)
    f0 = plan[0]["fold"]
    train = folds != f0
    t0 = time.time()
    base, _ = mb.sel.kernels(E, C, train)
    K = sum(base[b] for b in mb.pp.IF3)
    res["seconds"]["ridge_kernel_per_fold"] = time.time() - t0
    ts = []
    for d in [d for d in plan if d["fold"] == f0][:200]:
        y = Y[d["task"]].values[d["idx"]]
        t1 = time.perf_counter()
        mb.sel.fit(K, d["idx"], d["te"], y * 2 - 1)
        ts.append(time.perf_counter() - t1)
    res["seconds"]["ridge_fit_median"] = float(np.median(ts))
    res["seconds"]["ridge_fit_timed_n"] = len(ts)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
