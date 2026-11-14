#!/usr/bin/env python
"""Benchmark summary numbers for Fig. 2 (compute node only). Writes results/figures/fig2_bench.csv (summaries only).

Reproduces the pre-specified families exactly by reusing their code paths and seeds:
  P1        stratified readout (fixed tile set) minus each of four MIL procedures, 5-encoder mean, TCGA and SR386, n = 50, 100
            (method_benchmark.report: crossed_for, seed SEED + 31 + (cohort == sr386), 16-contrast max-T).
  TI        stratified readout minus tissue-informed ABMIL, UNI2-h, Prov-GigaPath and their mean, TCGA and SR386
            (supervised_mil.report primary family, seed SEED + j).
Added for the figure (labelled as such in the caption):
  MEANPOOL  stratified readout minus mean pooling on the same fixed tile set, 5-encoder mean, TCGA and SR386, max-T over 4.
  TRANSFER  TCGA -> SR386: stratified readout minus mean pooling and each MIL procedure, 5-encoder mean, max-T over 10;
            and minus tissue-informed ABMIL (supervised_mil secondary family c, seed SEED + 2).
Absolute task-averaged AUCs: 5-encoder (or 2-encoder) mean with unadjusted 95% intervals, and per-encoder point estimates.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402
import review_r2 as r2  # noqa: E402
import supervised_mil as sm  # noqa: E402

bs, ENCS, METHODS, NS, B = mb.bs, mb.ENCS, mb.METHODS, mb.MIL_SIZES, mb.B
OUT = os.path.join(mb.ROOT, "results/figures/fig2_bench.csv")
rows = []


def add(family, contrast, fm, setting, n, est, lo=np.nan, hi=np.nan, crit=np.nan):
    rows.append(dict(family=family, contrast=contrast, fm=fm, setting=setting, n=n, est=est, lo=lo, hi=hi, crit=crit))


def mean_over(est, arm, n, encs):
    return float(np.mean([est[(f"{e}|{arm}", n)] for e in encs]))


def absolute(setting, point, boot, arms, encs, tag):
    for a in arms:
        for n in NS:
            pt = mean_over(point, a, n, encs)
            dist = [mean_over(b, a, n, encs) for b in boot]
            lo, hi = np.nanpercentile(dist, [2.5, 97.5])
            add(f"abs_{tag}", a, "mean", setting, n, pt, lo, hi)
            for e in encs:
                add(f"abs_{tag}", a, e, setting, n, point[(f"{e}|{a}", n)])


def family(name, pt, bt):
    iv, c = bs.max_t(pt, bt)
    for (con, s, n), v in pt.items():
        add(name, con, "mean", s, n, v, iv[(con, s, n)][0], iv[(con, s, n)][1], c)
    print(name, len(pt), "contrasts, c =", round(c, 3), flush=True)


def main():
    mil_arms = [f"{e}|{m}" for e in ENCS for m in METHODS]
    ridge_arms = [f"{e}|{k}" for e in ENCS for k in ("E_uni_cap", "E_if3_cap", "E_uni", "E_if3")] + ["conch_v15_512|E_uni", "conch_v15_512|E_if3", "S_gigapath", "S_titan"]
    point, boot = {}, {}
    for c in ("tcga", "sr386"):
        cr, _ = mb.crossed_for(c, mil_arms + ridge_arms, NS)
        point[c], boot[c] = cr.estimate(), cr.replicates(B, mb.SEED + 31 + (c == "sr386"))
        absolute(c, point[c], boot[c], ["E_if3_cap", "E_uni_cap", *METHODS], ENCS, "five")
    # P1, exactly as in method_benchmark.report
    pt, bt = {}, [{} for _ in range(B)]
    for m in METHODS:
        for c in ("tcga", "sr386"):
            for n in NS:
                f = lambda est: float(np.mean([est[(f"{e}|E_if3_cap", n)] - est[(f"{e}|{m}", n)] for e in ENCS]))
                pt[(m, c, n)] = f(point[c])
                for b in range(B):
                    bt[b][(m, c, n)] = f(boot[c][b])
    family("P1", pt, bt)
    # mean pooling on the same tile set (figure family)
    pt, bt = {}, [{} for _ in range(B)]
    for c in ("tcga", "sr386"):
        for n in NS:
            f = lambda est: float(np.mean([est[(f"{e}|E_if3_cap", n)] - est[(f"{e}|E_uni_cap", n)] for e in ENCS]))
            pt[("MeanPool", c, n)] = f(point[c])
            for b in range(B):
                bt[b][("MeanPool", c, n)] = f(boot[c][b])
    family("MEANPOOL", pt, bt)
    # transfer TCGA -> SR386 (figure family)
    s = "tcga_to_sr386"
    cr, _ = mb.crossed_for(s, mil_arms + ridge_arms, NS)
    est, reps = cr.estimate(), cr.replicates(B, mb.SEED + 33)
    absolute(s, est, reps, ["E_if3_cap", "E_uni_cap", *METHODS], ENCS, "five")
    pt, bt = {}, [{} for _ in range(B)]
    for m in ("E_uni_cap", *METHODS):
        lab = "MeanPool" if m == "E_uni_cap" else m
        for n in NS:
            f = lambda est: float(np.mean([est[(f"{e}|E_if3_cap", n)] - est[(f"{e}|{m}", n)] for e in ENCS]))
            pt[(lab, s, n)] = f(est)
            for b in range(B):
                bt[b][(lab, s, n)] = f(reps[b])
    family("TRANSFER", pt, bt)
    # tissue-informed ABMIL, exactly as in supervised_mil.report
    arms = [f"{e}|{a}" for e in sm.FMS for a in ("E_uni_cap", "E_comp_cap", "E_if3_cap", "ABMIL", sm.ARM)]
    est2, reps2 = {}, {}
    for j, s in enumerate(mb.SETTINGS):
        sc = r2.scores_of(s, mil=True)
        sc.update(sm.t_scores(s))
        cr = r1.crossed(s, sc, arms, NS)
        est2[s], reps2[s] = cr.estimate(), cr.replicates(sm.B, sm.SEED + j)
        absolute(s, est2[s], reps2[s], ["E_if3_cap", sm.ARM, "ABMIL"], sm.FMS, "two")
    for name, settings in (("TI", ("tcga", "sr386")), ("TI_transfer", ("tcga_to_sr386",))):
        pairs = sm.pairs2("if3cap-ABMIL_T", "E_if3_cap", sm.ARM)
        if name == "TI_transfer":
            pairs = {**pairs, **sm.pairs2("ABMIL_T-ABMIL", sm.ARM, "ABMIL")}
        pt, bt = {}, [dict() for _ in range(sm.B)]
        for s in settings:
            pt.update({(c, s, n): v for (c, n), v in r1.contrast(est2[s], pairs, NS).items()})
            for b in range(sm.B):
                bt[b].update({(c, s, n): v for (c, n), v in r1.contrast(reps2[s][b], pairs, NS).items()})
        family(name, pt, bt)
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    t.to_csv(OUT, index=False, float_format="%.5f")
    pd.set_option("display.width", 220, "display.max_rows", 400)
    print(t[t.fm == "mean"].round(4).to_string(index=False), flush=True)
    print("written", OUT, len(t), flush=True)


if __name__ == "__main__":
    main()
