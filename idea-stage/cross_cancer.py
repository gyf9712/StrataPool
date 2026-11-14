#!/usr/bin/env python
"""Tissue-structured readouts on further TCGA cancer types (STRUCTURED_READOUT_PROTOCOL.md, part B). Compute node only.

UNI2-h public features, colorectal tissue classifier unchanged, protocol of the earlier cross-cancer analyses: site-whole
folds, the same draw sequence as partition_pilot.run (so mean pooling and the main readout reproduce the saved tables),
family-balanced site-centred AUC, bootstrap over task families. Only n = 50 and 100 are fitted.
Usage: cross_cancer.py run <CANCER>   |   cross_cancer.py summary
"""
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
import composition as cp
import confirm_cancer as cc
import external_validation as ev
import fm_benchmark as fb
import head_quality as hq
import idea_pilot as ip
import partition_features as pf
import partition_pilot as pp

SEED, OUT = ip.SEED, cv.OUT
RES = os.path.join(ip.ROOT, "results/structured")
NS = (50, 100)
RHO = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
CANCERS = ("LUAD", "BRCA", "HNSC", "BLCA")
PAIRS = (("E_used", "E_uni"), ("E_std", "E_uni"), ("E_stdU", "E_uni"), ("E_tum", "E_uni"), ("E_comp", "E_uni"), ("E_if3", "E_uni"), ("E_mix", "E_uni"), ("E_null", "E_uni"),
         ("E_std", "E_used"), ("E_comp", "E_std"), ("E_if3", "E_comp"), ("E_comp", "E_null"), ("E_if3", "E_null"), ("E_mix", "E_comp"), ("E_mix", "E_std"), ("E_std", "E_tum"),
         ("E_km8", "E_uni"), ("E_if3", "E_km8"))


def kernels(E, C, bt, train, km):
    base, lib = sel.kernels(E, C, train)
    d = dict(mu=C["comp"].astype(np.float64), bt=bt)
    used, std, w, pbar = cp.pooled(d, train)
    m = cp.filled(d["mu"], train)
    Z = {"E_used": cv.scale_block(used, train), "E_std": cv.scale_block(std, train), "E_stdU": cv.scale_block(m.mean(1), train)}
    K = {"E_uni": lib["E_uni"], "E_comp": lib["E_comp"], "E_tum": base["tum"], "E_if3": sum(base[b] for b in pp.IF3), "E_null": ev.null_kernel(C, train)}
    K.update({a: z @ z.T for a, z in Z.items()})
    tr = np.where(train)[0]
    norm = lambda M: M / max(np.mean(np.diag(M)[tr]), 1e-12)
    for name, arr in km.items():
        K[name] = pp.kernel(arr, train)
    return K, norm(K["E_std"]), norm(K["E_comp"])


def run(cancer):
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 60)
    os.makedirs(RES, exist_ok=True)
    meta, folds, Y, fam, only, C, E = cc.setup(cancer)
    z = np.load(cc.path(cancer), allow_pickle=True)
    bt, counts = z["block_tiles"].astype(float), z["counts"].astype(float)
    sites = meta.site.values
    kmz = None
    p_new = os.path.join(pf.OUTDIR, f"new_{cancer}.npz")
    if os.path.exists(p_new):
        zn = np.load(p_new, allow_pickle=True)
        if [str(k) for k in zn["keys"]] == list(meta.index):
            kmz = zn
    print(f"{cancer}: patients {len(meta)}, sites {meta.site.nunique()}, prototype arm {'yes' if kmz is not None else 'no'}", flush=True)
    # label-free descriptors
    gmap = hq.group_map(fb.head_of(fb.ANCHOR))
    g5 = np.stack([counts[:, gmap == k].sum(1) for k in range(5)], 1)
    shares = g5 / np.maximum(g5.sum(1, keepdims=True), 1)
    d_all = dict(mu=C["comp"].astype(np.float64), bt=bt)
    used, std, w, pbar = cp.pooled(d_all, np.ones(len(meta), bool))
    tr_ = lambda Zm: float(((Zm - Zm.mean(0)) ** 2).sum() / (len(Zm) - 1))
    desc = dict(cancer=cancer, patients=len(meta), sites=int(meta.site.nunique()), displacement_ratio=tr_(used - std) / tr_(used), composition_sd=float(w.std(0).mean()),
                **{f"share_{g}": float(np.median(shares[:, k])) for k, g in enumerate(hq.GROUPS)},
                **{f"missing_{g}": float((bt[:, k] < 10).mean()) for k, g in enumerate(("tumour", "stroma", "immune", "other"))})
    draws = np.random.default_rng(SEED)
    rows, rho = [], []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        km = {} if kmz is None else {f"E_km8_s{s}": kmz[f"f{f}_K8_s{s}"] for s in pf.SEEDS}
        K, Ks, Kc = kernels(E, C, bt, train, km)
        for t in ip.tasks_in(Y, only, f):
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            te_i = np.where(te)[0]
            head = dict(fold=int(f), family=ip.report_family(fam[t]), task=t)
            for n in cv.SIZES:
                if len(pool) < n:
                    continue
                for rep in range(cv.REPS):
                    idx = draws.choice(pool, n, replace=False)
                    if n not in NS:
                        continue
                    b = dict(head, n=n, rep=rep)
                    y = lab[idx]
                    if len(np.unique(y)) < 2:
                        rows += [dict(b, arm=a, within=0.5, failed=1) for a in list(K) + ["E_mix"]]
                        continue
                    for a, M in K.items():
                        s = sel.fit(M, idx, te_i, y * 2 - 1)[1]
                        rows.append(dict(b, arm=a, failed=0, within=roc_auc_score(lab[te], cs.centred(s, sites[te]))))
                    best = (-np.inf, None, None)
                    for r in RHO:
                        evd, s = sel.fit((1 - r) * Ks + r * Kc, idx, te_i, y * 2 - 1)
                        if evd > best[0]:
                            best = (evd, s, r)
                    rows.append(dict(b, arm="E_mix", failed=0, within=roc_auc_score(lab[te], cs.centred(best[1], sites[te]))))
                    rho.append(dict(family=head["family"], task=t, n=n, rho=best[2]))
        print("fold", f, "rows", len(rows), flush=True)
    r = pp.merge_seeds(pd.DataFrame(rows).assign(auc=np.nan))
    r.to_csv(os.path.join(OUT, f"cross_{cancer}.tsv.gz"), sep="\t", index=False)
    wide = ce.family_means(r, "within")
    print(f"\n===== {cancer}: family-balanced site-centred AUC\n" + wide.groupby(level="n").mean().round(4).to_string())
    res = pp.diffs(wide, PAIRS, cancer)
    rho = pd.DataFrame(rho)
    desc.update({f"rho_{n}": float(rho[rho.n == n].rho.mean()) for n in NS})
    print("\nselected rho by family\n" + rho.groupby(["family", "n"]).rho.mean().unstack("n").round(3).to_string())
    for a, b in (("E_std", "E_uni"), ("E_if3", "E_uni"), ("E_comp", "E_std")):
        print(f"\n{a} - {b} by family\n" + (wide[a] - wide[b]).unstack("n").round(3).to_string())
    t = r[~r.task.str.startswith("rna")].groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "task"]).mean().unstack("arm")
    tl = pd.DataFrame({"mean_pooling": t["E_uni"], "std-uni": t["E_std"] - t["E_uni"], "tum-uni": t["E_tum"] - t["E_uni"], "if3-uni": t["E_if3"] - t["E_uni"], "comp-std": t["E_comp"] - t["E_std"]})
    print("\ntask level (tasks other than expression modules)\n" + tl.round(3).to_string())
    tl.to_csv(os.path.join(RES, f"cross_tasks_{cancer}.csv"), float_format="%.4f")
    out = pd.DataFrame([dict(cancer=cancer, a=a, b=b, n=n, est=m, lo=lo, hi=hi) for (a, b, n), (m, lo, hi) in res.items()])
    out.to_csv(os.path.join(RES, f"cross_contrasts_{cancer}.csv"), index=False, float_format="%.5f")
    absol = wide.groupby(level="n").mean()
    absol.assign(cancer=cancer).to_csv(os.path.join(RES, f"cross_auc_{cancer}.csv"), float_format="%.4f")
    pd.DataFrame([desc]).to_csv(os.path.join(RES, f"cross_desc_{cancer}.csv"), index=False, float_format="%.4f")
    print("\ndescriptors", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in desc.items()}, flush=True)


def summary(_=None):
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 60)
    have = [c for c in CANCERS if os.path.exists(os.path.join(RES, f"cross_contrasts_{c}.csv"))]
    con = pd.concat([pd.read_csv(os.path.join(RES, f"cross_contrasts_{c}.csv")) for c in have])
    con["contrast"] = con.a + " - " + con.b
    con["cell"] = [f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]" for e, lo, hi in zip(con.est, con.lo, con.hi)]
    print("contrasts (family-balanced, family bootstrap)\n" + con.pivot_table(index="contrast", columns=["cancer", "n"], values="cell", aggfunc="first").to_string())
    desc = pd.concat([pd.read_csv(os.path.join(RES, f"cross_desc_{c}.csv")) for c in have]).set_index("cancer")
    print("\nlabel-free descriptors\n" + desc.round(3).T.to_string())
    g = con[con.n == 100].pivot_table(index="cancer", columns="contrast", values="est")
    tab = desc[["displacement_ratio", "composition_sd", "share_tumour", "share_unused", "rho_100"]].join(g[["E_std - E_used", "E_comp - E_std", "E_if3 - E_uni", "E_comp - E_null", "E_tum - E_uni"]])
    print("\ndescriptors against gains at n = 100 (four cancers; descriptive)\n" + tab.round(3).to_string(), flush=True)
    tab.to_csv(os.path.join(RES, "cross_summary.csv"), float_format="%.4f")


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]](*sys.argv[2:])
