#!/usr/bin/env python
"""Summary numbers for Fig. 2, Fig. 3 and the Results text (compute node only). Reads saved scores; writes one CSV of summaries.

Fig. 2  stratified readout (main, with interface strata) minus mean pooling, per encoder and 5-encoder mean, TCGA, SR386,
        TCGA -> SR386, TCGA -> CPTAC, n = 50 and 100; one max-T family over all 48 contrasts.
        Secondary family: interface increment (main readout minus four-stratum readout), 5-encoder mean, 8 contrasts.
Fig. 3a additive decomposition (identical arms and seed as composition.py report, so numbers match COMPOSITION_RESULTS).
Fig. 3b controls against mean pooling (standardised, four-stratum, shuffled strata, regression-adjusted), 5-encoder mean,
        one max-T family over 24 contrasts.
Absolute task-averaged AUCs (5-encoder mean, unadjusted 95% intervals) for the arms shown.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402
import composition as cp  # noqa: E402

bs, ENCS, B = mb.bs, mb.ENCS, 2000
NS = (50, 100)
SEED = mb.SEED + 1300
OUT = os.path.join(mb.ROOT, "results/figures/fig23_data.csv")
rows = []


def fam(name, pairs, crs, seed_of, settings):
    pt, bt = {}, [dict() for _ in range(B)]
    for s in settings:
        est, reps = crs[s].estimate(), crs[s].replicates(B, seed_of(s))
        pt.update({(c, s, n): v for (c, n), v in r1.contrast(est, pairs, NS).items()})
        for b in range(B):
            bt[b].update({(c, s, n): v for (c, n), v in r1.contrast(reps[b], pairs, NS).items()})
    iv, c = bs.max_t(pt, bt)
    for (lab, s, n), v in pt.items():
        fm, con = lab.split(":", 1)
        rows.append(dict(family=name, contrast=con, fm=fm, setting=s, n=n, est=v, lo=iv[(lab, s, n)][0], hi=iv[(lab, s, n)][1], crit=c, size=len(pt)))
    print(name, "contrasts", len(pt), "c =", round(c, 3), flush=True)


def absolute(name, crs, arms, settings, seed_of):
    for s in settings:
        est, reps = crs[s].estimate(), crs[s].replicates(B, seed_of(s))
        for a in arms:
            for n in NS:
                pts = {(a, n): float(np.mean([est[(f"{e}|{a}", n)] for e in ENCS]))}
                bts = [{(a, n): float(np.mean([reps[b][(f"{e}|{a}", n)] for e in ENCS]))} for b in range(B)]
                lo, hi = r1.unadj(pts, bts)[(a, n)]
                rows.append(dict(family=name, contrast=a, fm="mean5", setting=s, n=n, est=pts[(a, n)], lo=lo, hi=hi, crit=np.nan, size=np.nan))


def per_fm_and_mean(lab, a, b):
    p = {f"{e}:{lab}": (f"{e}|{a}", f"{e}|{b}") for e in ENCS}
    p[f"mean5:{lab}"] = [(f"{e}|{a}", f"{e}|{b}") for e in ENCS]
    return p


def main():
    # ---------- Fig. 2 ----------
    S2 = ("tcga", "sr386", "tcga_to_sr386", "tcga_to_cptac")
    arms2 = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_if3", "E_comp")]
    cr2 = {s: r1.crossed(s, r1.all_scores(s), arms2, NS) for s in S2}
    seed2 = lambda s: SEED + S2.index(s)
    fam("fig2_main", per_fm_and_mean("strat-mean", "E_if3", "E_uni"), cr2, seed2, S2)
    fam("fig2_interface", {"mean5:interface": [(f"{e}|E_if3", f"{e}|E_comp") for e in ENCS]}, cr2, seed2, S2)
    absolute("abs_fig2", cr2, ("E_uni", "E_if3"), S2, seed2)
    # ---------- Fig. 3a: same arms and seed as composition.py report ----------
    S3 = cp.SETTINGS
    arms3 = [f"{e}|{a}" for e in ENCS for a in cp.ARMS]
    cr3 = {}
    for s in S3:
        with open(os.path.join(cp.OUT, f"composition_{s}.pkl"), "rb") as f:
            cr3[s] = r1.crossed(s, pickle.load(f), arms3, NS)
    fam("fig3a_chain", cp.pairs_mean(cp.CHAIN), cr3, lambda s: cp.SEED + S3.index(s), S3)
    # ---------- Fig. 3b: controls against mean pooling ----------
    arms3b = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_std", "E_comp", "E_resid", "E_null")]
    cr3b = {}
    for s in S3:
        with open(os.path.join(cp.OUT, f"composition_{s}.pkl"), "rb") as f:
            sc = pickle.load(f)
        with open(os.path.join(mb.MB, "scores", f"review_r1_{s}.pkl"), "rb") as f:
            sc.update({k: v for k, v in pickle.load(f).items() if k[0].endswith("|E_null")})
        cr3b[s] = r1.crossed(s, sc, arms3b, NS)
    ctrl = {}
    for lab, a in (("standardised", "E_std"), ("stratified4", "E_comp"), ("shuffled", "E_null"), ("regadj", "E_resid")):
        ctrl[f"mean5:{lab}-mean"] = [(f"{e}|{a}", f"{e}|E_uni") for e in ENCS]
    fam("fig3b_controls", ctrl, cr3b, lambda s: SEED + 10 + S3.index(s), S3)
    absolute("abs_fig3", cr3b, ("E_uni", "E_std", "E_comp", "E_resid", "E_null"), S3, lambda s: SEED + 10 + S3.index(s))
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    t.to_csv(OUT, index=False, float_format="%.5f")
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print(t[t.fm == "mean5"].round(4).to_string(index=False), flush=True)
    print("written", OUT, len(t), flush=True)


if __name__ == "__main__":
    main()
