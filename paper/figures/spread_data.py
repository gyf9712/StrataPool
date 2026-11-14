#!/usr/bin/env python
"""Between-encoder AUC range under mean pooling and under the tissue-stratified readout (compute node only).

Range R = max over the five encoders of task-averaged AUC minus the min, on the fixed tile set (as in Fig. 2).
Delta R = R(mean pooling) - R(stratified). Uncertainty: the same crossed bootstrap replicates as Fig. 2 (patients and training
repeats resampled jointly for all encoders and both readouts, same seeds), extrema recomputed in every replicate; percentile 95%
intervals per setting and n. Leave-one-encoder-out: Delta R after removing each encoder from both readouts.
Writes results/figures/spread.csv (summaries only)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402

ENCS, METHODS, NS, B = mb.ENCS, mb.METHODS, mb.MIL_SIZES, mb.B
OUT = os.path.join(mb.ROOT, "results/figures/spread.csv")


def rng_of(est, arm, n, encs):
    v = [est[(f"{e}|{arm}", n)] for e in encs]
    return max(v) - min(v)


def main():
    mil_arms = [f"{e}|{m}" for e in ENCS for m in METHODS]
    ridge_arms = [f"{e}|{k}" for e in ENCS for k in ("E_uni_cap", "E_if3_cap", "E_uni", "E_if3")] + ["conch_v15_512|E_uni", "conch_v15_512|E_if3", "S_gigapath", "S_titan"]
    seeds = {"tcga": mb.SEED + 31, "sr386": mb.SEED + 32, "tcga_to_sr386": mb.SEED + 33}
    rows = []
    for s, seed in seeds.items():
        cr, _ = mb.crossed_for(s, mil_arms + ridge_arms, NS)
        est, reps = cr.estimate(), cr.replicates(B, seed)
        for n in NS:
            for arm in ("E_uni_cap", "E_if3_cap", "ABMIL"):
                rows.append(dict(kind="range", setting=s, n=n, arm=arm, est=rng_of(est, arm, n, ENCS)))
            d = rng_of(est, "E_uni_cap", n, ENCS) - rng_of(est, "E_if3_cap", n, ENCS)
            dist = np.array([rng_of(r, "E_uni_cap", n, ENCS) - rng_of(r, "E_if3_cap", n, ENCS) for r in reps])
            lo, hi = np.nanpercentile(dist, [2.5, 97.5])
            rows.append(dict(kind="delta_range", setting=s, n=n, arm="mean-strat", est=d, lo=lo, hi=hi, share_gt0=float((dist > 0).mean())))
            for drop in ENCS:
                keep = [e for e in ENCS if e != drop]
                rows.append(dict(kind="loeo", setting=s, n=n, arm=f"drop:{drop}",
                                 est=rng_of(est, "E_uni_cap", n, keep) - rng_of(est, "E_if3_cap", n, keep)))
            # each encoder's own gain against the mean-pooling range (the TCGA statement)
            for e in ENCS:
                rows.append(dict(kind="gain", setting=s, n=n, arm=e, est=est[(f"{e}|E_if3_cap", n)] - est[(f"{e}|E_uni_cap", n)]))
        print(s, "done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False, float_format="%.5f")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(t[t.kind.isin(["range", "delta_range"])].round(4).to_string(index=False), flush=True)
    print(t[t.kind == "loeo"].pivot_table(index=["setting", "n"], columns="arm", values="est").round(4).to_string(), flush=True)
    print("written", OUT, flush=True)


if __name__ == "__main__":
    main()
