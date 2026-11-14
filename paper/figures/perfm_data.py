#!/usr/bin/env python
"""Per-encoder summary numbers for Figs. 3 and 4 (compute node only). Writes results/figures/perfm.csv (summaries only).

decomp     per-encoder additive decomposition D1..D4, reproducing composition.py's secondary per-encoder families
           (same arms, same seed per setting, one max-T family per setting over 40 contrasts).
controls   per-encoder controls against mean pooling (standardised, four-stratum, shuffled strata, regression-adjusted);
           one max-T family per setting over 40 contrasts (new seed).
msi        MSI/dMMR in TCGA, all five encoders: out-of-fold AUC of the stratified readout and of mean pooling (readouts fitted on
           the labelled patients of the other site folds), and the AUC of each stratum's contribution used alone.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402
import composition as cp  # noqa: E402
import idea_pilot as ip  # noqa: E402

bs, ENCS, NS, B = mb.bs, mb.ENCS, cp.NS, cp.B
SEED = mb.SEED + 1400
OUT = os.path.join(mb.ROOT, "results/figures/perfm.csv")
rows = []


def family(name, pairs, est, reps, s):
    pt = {(c, s, n): v for (c, n), v in r1.contrast(est, pairs, NS).items()}
    bt = [{(c, s, n): v for (c, n), v in r1.contrast(reps[b], pairs, NS).items()} for b in range(B)]
    iv, c = bs.max_t(pt, bt)
    for (lab, s_, n), v in pt.items():
        fm, con = lab.split(":", 1)
        rows.append(dict(family=name, contrast=con, fm=fm, setting=s_, n=n, est=v, lo=iv[(lab, s_, n)][0], hi=iv[(lab, s_, n)][1], crit=c))
    print(name, s, len(pt), "contrasts, c =", round(c, 3), flush=True)


def decomposition():
    arms = [f"{e}|{a}" for e in ENCS for a in cp.ARMS]
    for j, s in enumerate(cp.SETTINGS):
        with open(os.path.join(cp.OUT, f"composition_{s}.pkl"), "rb") as f:
            sc = pickle.load(f)
        cr = r1.crossed(s, sc, arms, NS)
        est, reps = cr.estimate(), cr.replicates(B, cp.SEED + j)
        family("decomp", cp.pairs_fm(cp.CHAIN), est, reps, s)
        with open(os.path.join(mb.MB, "scores", f"review_r1_{s}.pkl"), "rb") as f:
            sc.update({k: v for k, v in pickle.load(f).items() if k[0].endswith("|E_null")})
        arms2 = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_std", "E_comp", "E_resid", "E_null")]
        cr2 = r1.crossed(s, sc, arms2, NS)
        est2, reps2 = cr2.estimate(), cr2.replicates(B, SEED + j)
        ctrl = {f"{e}:{lab}-mean": (f"{e}|{a}", f"{e}|E_uni") for e in ENCS
                for lab, a in (("standardised", "E_std"), ("stratified4", "E_comp"), ("shuffled", "E_null"), ("regadj", "E_resid"))}
        family("controls", ctrl, est2, reps2, s)


def msi():
    names = mb.names_of("tcga")
    _, Y, folds = mb.setup("tcga")
    y = Y["MSI_or_dMMR"].values
    lab = ~np.isnan(y)
    for e in ENCS:
        E, C, _, _ = r1.native(e, "tcga", names)
        blocks = {"tum": C["comp"][:, 0], "str": C["comp"][:, 1], "oth": C["comp"][:, 3], "ft": C["iface"][:, 0], "fh": C["iface"][:, 1]}
        s_strat, s_mean = np.full(len(names), np.nan), np.full(len(names), np.nan)
        contrib = {b: np.full(len(names), np.nan) for b in blocks}
        for f in np.unique(folds):
            train, te = folds != f, (folds == f) & lab
            tr = train & lab
            Z = {}
            for b, Bk in blocks.items():
                mu, sd = np.nanmean(Bk[train], 0), np.nanstd(Bk[train], 0).mean() + 1e-9
                Z[b] = np.nan_to_num((Bk - mu) / sd)
            Zc = np.concatenate(list(Z.values()), 1)
            w, _ = ip.evidence_fit(Zc[tr], y[tr] * 2 - 1)
            s_strat[te] = Zc[te] @ w
            d = Z["tum"].shape[1]
            for i, b in enumerate(blocks):
                contrib[b][te] = Z[b][te] @ w[i * d:(i + 1) * d]
            Zu = (E - E[train].mean(0)) / (E[train].std(0).mean() + 1e-9)
            wu, _ = ip.evidence_fit(Zu[tr], y[tr] * 2 - 1)
            s_mean[te] = Zu[te] @ wu
        rows.append(dict(family="msi", contrast="stratified", fm=e, setting="tcga", n=int(lab.sum()), est=roc_auc_score(y[lab], s_strat[lab])))
        rows.append(dict(family="msi", contrast="mean", fm=e, setting="tcga", n=int(lab.sum()), est=roc_auc_score(y[lab], s_mean[lab])))
        for b, v in contrib.items():
            ok = lab & np.isfinite(v)
            rows.append(dict(family="msi", contrast=f"stratum_{b}", fm=e, setting="tcga", n=int(ok.sum()), est=roc_auc_score(y[ok], v[ok])))
        print("msi", e, "done", flush=True)


def main():
    decomposition()
    msi()
    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False, float_format="%.5f")
    pd.set_option("display.width", 200, "display.max_rows", 400)
    print(t[t.family == "msi"].round(3).to_string(index=False), flush=True)
    print("written", OUT, len(t), flush=True)


if __name__ == "__main__":
    main()
