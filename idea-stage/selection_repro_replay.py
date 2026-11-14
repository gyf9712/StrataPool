"""Replays the draws of the fixed-arm rows that did not reproduce and refits them three ways. Fixed arms only, no selector rows."""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_site_check as cs
import cell_vs_embedding as cv
import compartment_selection as sel
import compartment_vs_embedding as ce
import idea_pilot as ip

ARMS = ("E_uni", "E_tum", "E_comp", "E_comp3", "E_if")
KEY = ["fold", "task", "n", "rep", "arm"]


def differing():
    new = pd.read_csv("results/idea_pilot/compartment_selection_aperio.tsv.gz", sep="\t", usecols=KEY + ["within"])
    old = pd.read_csv("results/idea_pilot/compartment_vs_embedding_aperio.tsv.gz", sep="\t", usecols=KEY + ["within"])
    m = new[new.arm.isin(ARMS)].merge(old[old.arm.isin(ARMS)], on=KEY, suffixes=("", "_old"))
    return m[(m.within - m.within_old).abs() > 1e-6]


def design(arm, E, C, train):
    if arm == "E_uni":
        return cv.scale_block(E, train)
    if arm == "E_tum":
        return ce.block(C["comp"][:, 0], train)
    if arm == "E_comp3":
        return ce.blocks(C["comp"][:, [0, 1, 3]], train)
    comp = ce.blocks(C["comp"], train)
    return comp if arm == "E_comp" else np.c_[comp, ce.blocks(C["iface"], train)]


def main():
    pd.set_option("display.width", 220)
    bad = differing()
    meta, E, _, _, _, keys = cv.load()
    C, _, _ = ce.load_compartments(keys)
    print("dtypes: means", E.dtype, "scale_block", cv.scale_block(E, np.ones(len(E), bool)).dtype, "comp", C["comp"].dtype, "block", ce.block(C["comp"][:, 0], np.ones(len(E), bool)).dtype, "iface", C["iface"].dtype)
    aperio = ~meta.site.isin(["AA", "AG"]).values
    m = meta[aperio]
    sites = m.site.values
    folds = ip.make_folds(m, 4, ())
    Y, fam, only = ip.build_tasks(m, folds)
    E, C = E[aperio], {k: v[aperio] for k, v in C.items()}
    want = {(r.fold, r.task, r.n, r.rep): r for r in bad.itertuples()}
    draws = np.random.default_rng(ip.SEED)
    rows = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        for t in ip.tasks_in(Y, only, f):
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            for n in cv.SIZES:
                if len(pool) < n:
                    continue
                for rep in range(cv.REPS):
                    idx = draws.choice(pool, n, replace=False)
                    r = want.get((f, t, n, rep))
                    if r is None:
                        continue
                    Z = design(r.arm, E, C, train)
                    y = lab[idx] * 2 - 1
                    auc = lambda s: roc_auc_score(lab[te], cs.centred(s, sites[te]))
                    w, ev = ip.evidence_fit(Z[idx], y)
                    Z64 = Z.astype(np.float64)
                    w64, ev64 = ip.evidence_fit(Z64[idx], y)
                    K = Z @ Z.T
                    ev_d, s_d = sel.fit(K, idx, np.where(te)[0], y)
                    rows.append(dict(task=t, n=n, rep=rep, arm=r.arm, stored_old=round(r.within_old, 4), stored_new=round(r.within, 4), primal=round(auc(Z[te] @ w), 4), dual=round(auc(s_d), 4), primal_f64=round(auc(Z64[te] @ w64), 4), ev_primal=round(float(ev), 4), ev_dual=round(float(ev_d), 4), ev_f64=round(float(ev64), 4)))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
