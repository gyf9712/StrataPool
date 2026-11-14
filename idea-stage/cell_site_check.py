#!/usr/bin/env python
"""Post hoc, after CELL_VS_EMBEDDING.txt: how much of each arm's AUC is between-site signal? Aperio sites only.

Two checks the protocol did not have. The embedding, shuffled within site, keeps only site means, as S does for cells.
Scores centred within each test site cannot rank patients by site, so that AUC is within-site signal, whichever way labels vary by site.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_vs_embedding as cv
import idea_pilot as ip

SIZES = (50, 100, 200)
REPS = 30


def centred(score, sites):
    out = score.astype(float).copy()
    for s in np.unique(sites):
        m = sites == s
        out[m] -= out[m].mean()
    return out


def main():
    pd.set_option("display.width", 200, "display.max_rows", 200)
    meta, E, C, n_c1, names, keys = cv.load()
    keep = ~meta.site.isin(["AA", "AG"]).values
    meta, E, C = meta[keep], E[keep], C[keep]
    sites = meta.site.values
    folds = ip.make_folds(meta, 4, ())
    Y, fam, only = ip.build_tasks(meta, folds)
    rng = np.random.default_rng(ip.SEED)
    null = np.random.default_rng(ip.SEED + 2)
    rows = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        Es, Cs = cv.scale_block(E, train), cv.standardise(C, train)
        perm = np.arange(len(Es))
        for s in np.unique(sites):
            i = np.where(sites == s)[0]
            perm[i] = null.permutation(i)
        arms = {"E_uni": Es, "C2": Cs, "E_shuffled": Es[perm], "C2_shuffled": Cs[perm]}
        for t in ip.tasks_in(Y, only, f):
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            for n in SIZES:
                if len(pool) < n:
                    continue
                for rep in range(REPS):
                    idx = rng.choice(pool, n, replace=False)
                    if len(np.unique(lab[idx])) < 2:
                        continue
                    y = lab[idx] * 2 - 1
                    for a, Z in arms.items():
                        w, _ = ip.evidence_fit(Z[idx], y)
                        sc = Z[te] @ w
                        rows.append(dict(fold=int(f), task=t, family=ip.report_family(fam[t]), n=n, arm=a, pooled=roc_auc_score(lab[te], sc), within=roc_auc_score(lab[te], centred(sc, sites[te]))))
        print("fold", f, "rows", len(rows), flush=True)
    r = pd.DataFrame(rows)
    fm = r.groupby(["n", "arm", "family", "task", "fold"])[["pooled", "within"]].mean().groupby(["n", "arm", "family", "task"]).mean().groupby(["n", "arm", "family"]).mean()
    print("\nfamily-balanced\n" + fm.groupby(["n", "arm"]).mean().unstack("arm").round(4).to_string())
    no_loc = fm[fm.index.get_level_values("family") != "location"]
    print("\nfamily-balanced without location\n" + no_loc.groupby(["n", "arm"]).mean().unstack("arm").round(4).to_string())
    boot = np.random.default_rng(ip.SEED + 3)
    for kind in ("pooled", "within"):
        wide = fm[kind].unstack("arm")
        print(f"\nE_uni - C2, {kind}")
        for n, g in wide.groupby(level="n"):
            for label, h in (("all families", g), ("no location", g[g.index.get_level_values("family") != "location"])):
                d = (h.E_uni - h.C2).values
                b = [boot.choice(d, len(d)).mean() for _ in range(2000)]
                print(f"  n={n:3d} {label:13s} {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}] over {len(d)}")
    print("\nby family at n=100\n" + fm.xs(100, level="n").unstack("arm").round(3).to_string())


if __name__ == "__main__":
    main()
