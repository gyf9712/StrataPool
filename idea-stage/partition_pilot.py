#!/usr/bin/env python
"""E_if3 and k-means partitions against the tissue head, on TCGA Aperio and SR386. Protocol: PARTITION_PRIOR_PROTOCOL.md, items 0 and 1.

Patients, folds and draws are those of compartment_selection.py and of external_validation.py analysis A, so fixed arms reproduce them.
qc prints label-shuffled AUCs and reproduction gaps only. Outputs hold task-level summaries only.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_site_check as cs
import cell_vs_embedding as cv
import compartment_selection as sel
import compartment_vs_embedding as ce
import external_validation as ev
import idea_pilot as ip
import partition_features as pf

SEED, OUT = ip.SEED, cv.OUT
FIXED = ("E_uni", "E_comp", "E_comp3", "E_if", "E_if3", "E_null")
IF3 = ("tum", "str", "oth", "ft", "fh")
MAIN_K = 8


def tcga():
    meta, E, _, _, _, keys = cv.load()
    C, _, _ = ce.load_compartments(keys)
    ap = ~meta.site.isin(["AA", "AG"]).values
    m = meta[ap]
    folds = ip.make_folds(m, 4, ())
    Y, fam, only = ip.build_tasks(m, folds)
    return m, folds, Y, fam, only, keys[ap], {k: v[ap] for k, v in C.items()}, E[ap]


def sr386():
    meta, E, C = ev.load_external("sr386")
    Y = ev.static_tasks(meta.index)
    strat = Y["MSI_or_dMMR"].fillna(-1).values
    folds = np.zeros(len(meta), int)
    for i, (_, te) in enumerate(StratifiedKFold(4, shuffle=True, random_state=SEED).split(strat, strat)):
        folds[te] = i
    return meta, folds, Y, C, E


def kernel(A, train):
    Z = ce.blocks(A, train)
    return Z @ Z.T


def fold_kernels(E, C, z, f, folds, frozen):
    """{arm: patient kernel}. frozen: SR386, where centres came from all of TCGA; otherwise this fold's own fit."""
    train = folds != f
    base, lib = sel.kernels(E, C, train)
    out = {a: lib[a] for a in FIXED if a in lib}
    out["E_if3"] = sum(base[b] for b in IF3)
    out["E_null"] = ev.null_kernel(C, train)
    tag = "all" if frozen else f"f{f}"
    for k in pf.KS:
        for s in pf.SEEDS:
            out[f"E_km{k}_s{s}"] = kernel(z[f"{tag}_K{k}_s{s}"], train)
        out[f"E_kmnull{k}"] = kernel(z[f"{tag}_K{k}_null"], train)
    if frozen:
        for s in pf.SEEDS:
            out[f"E_kmr{pf.REFIT_K}_s{s}"] = kernel(z[f"sr{f}_K{pf.REFIT_K}_s{s}"], train)
        out[f"E_kmrnull{pf.REFIT_K}"] = kernel(z[f"sr{f}_K{pf.REFIT_K}_null"], train)
    return out


def run(Y, tasks, family, folds, sites, E, C, z, frozen, sizes, floor, shuffle=None, keep=None, keep_arms=()):
    """keep collects test scores of keep_arms for tile_selection.patient_bootstrap; seeds of an arm share one entry."""
    draws = np.random.default_rng(SEED)
    rows = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        K = fold_kernels(E, C, z, f, folds, frozen)
        for t in tasks(f):
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < floor or (lab[te] == 0).sum() < floor:
                continue
            te_i = np.where(te)[0]
            head = dict(fold=int(f), family=family(t), task=t)
            for n in sizes:
                if len(pool) < n:
                    continue
                for rep in range(cv.REPS):
                    idx = draws.choice(pool, n, replace=False)
                    b = dict(head, n=n, rep=rep)
                    y = lab[idx] if shuffle is None else shuffle.permutation(lab[idx])
                    if len(np.unique(y)) < 2:
                        rows += [dict(b, arm=a, auc=0.5, within=0.5, failed=1) for a in K]
                        continue
                    for a, M in K.items():
                        s = sel.fit(M, idx, te_i, y * 2 - 1)[1]
                        rows.append(dict(b, arm=a, failed=0, auc=roc_auc_score(lab[te], s), within=roc_auc_score(lab[te], cs.centred(s, sites[te]))))
                        base = re.sub(r"_s\d$", "", a)
                        if keep is not None and base in keep_arms and n in (50, 100):
                            keep.setdefault((int(f), t, n, base), dict(te=te_i, lab=lab[te], s=[]))["s"].append(s)
        print("fold", f, "rows", len(rows), flush=True)
    return pd.DataFrame(rows)


def merge_seeds(r):
    r = r.assign(arm=[re.sub(r"_s\d$", "", a) for a in r.arm])
    return r.groupby(["fold", "family", "task", "n", "rep", "arm"], as_index=False)[["auc", "within", "failed"]].mean()


def reproduce(r, path, kind, rename=None):
    old = pd.read_csv(os.path.join(OUT, path), sep="\t")
    old = old[old.arm.isin(["E_uni", "E_if", "E_comp"])]
    m = r[r.arm.isin(["E_uni", "E_if", "E_comp"])].merge(old, on=["fold", "task", "n", "rep", "arm"], suffixes=("", "_old"), how="inner")
    d = (m[kind] - m[f"{kind}_old"]).abs()
    print(f"reproduce {path}: rows matched {len(m)} of {int(r.arm.isin(['E_uni', 'E_if', 'E_comp']).sum())}, share differing {float((d > 1e-6).mean()):.5f}, largest {float(d.max()):.6f}", flush=True)


def diffs(wide, pairs, title):
    boot = np.random.default_rng(SEED)
    print(f"paired differences, family bootstrap, {title}")
    res = {}
    for a, b in pairs:
        if a in wide and b in wide:
            for n, m, lo, hi, k in ev.fam_diff(wide, a, b, boot):
                res[(a, b, n)] = (m, lo, hi)
                print(f"  {a:9s} - {b:9s} n={n:3d}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] over {k} families")
    return res


PAIRS = (("E_if3", "E_if"), ("E_km8", "E_comp"), ("E_km8", "E_kmnull8"), ("E_km4", "E_comp"), ("E_km16", "E_comp"), ("E_kmnull8", "E_uni"), ("E_kmr8", "E_comp"), ("E_kmr8", "E_km8"), ("E_kmr8", "E_kmrnull8"),("E_comp", "E_null"), ("E_if", "E_comp"), ("E_comp", "E_uni"), ("E_km8", "E_uni"))


def summarise(r, kind, title):
    w = ce.family_means(r[r.family != "survival"], kind)
    print(f"\n===== {title}: {kind}, family-balanced\n" + w.groupby(level="n").mean().round(4).to_string())
    res = diffs(w, PAIRS, title)
    print("\nfamily level, n=50 and n=100")
    for n in (50, 100):
        print(f"n={n}\n" + w.xs(n, level="n")[[a for a in ("E_uni", "E_comp", "E_if", "E_if3", "E_km4", "E_km8", "E_km16", "E_kmnull8", "E_kmr8", "E_kmrnull8") if a in w]].round(3).to_string())
    print("\nE_km8 - E_comp, family median", (w["E_km8"] - w["E_comp"]).groupby(level="n").median().round(4).to_dict(), "; E_if3 - E_if, family median", (w["E_if3"] - w["E_if"]).groupby(level="n").median().round(4).to_dict())
    return res


def seed_spread(r, kind):
    a = r[r.arm.str.startswith("E_km8_s") & (r.family != "survival")]
    print("E_km8 by seed", {s: round(float(ce.family_means(g, kind).groupby(level="n").mean().mean().iloc[0]), 4) for s, g in a.groupby("arm")}, flush=True)


def item1(both, arm, null, title):
    g = {c: [both[c][(arm[c], "E_comp", n)] for n in (50, 100)] for c in both}
    nl = {c: [both[c][(arm[c], null[c], n)][0] for n in (50, 100)] for c in both}
    match = all(d[0] >= -.003 and d[1] > -.01 for c in g for d in g[c]) and all(v >= .01 for c in nl for v in nl[c])
    loss = all(d[0] < -.010 and d[2] < 0 for c in g for d in g[c])
    print(f"ITEM 1, {title}:", "match: no tissue head needed" if match else "clear loss: tissue semantics carry the gain" if loss else "cannot separate")


def verdict(both):
    ok0 = all(both[c][("E_if3", "E_if", n)][0] >= -.002 for c in both for n in (50, 100))
    print("\nITEM 0:", "E_if3 is a joint baseline" if ok0 else "E_if stays the only baseline")
    item1(both, dict(TCGA="E_km8", SR386="E_km8"), dict(TCGA="E_kmnull8", SR386="E_kmnull8"), "locked verdict, SR386 centres frozen from TCGA")
    item1(both, dict(TCGA="E_km8", SR386="E_kmr8"), dict(TCGA="E_kmnull8", SR386="E_kmrnull8"), "same-cohort verdict, SR386 centres refitted")


def checks(Y, tasks, family, folds, sites, E, C, z, frozen, title):
    r = run(Y, tasks, family, folds, sites, E, C, z, frozen, (100,), 8, shuffle=np.random.default_rng(SEED + 2))
    r = merge_seeds(r[r.failed == 0])
    print(f"check 3, {title}, shuffled labels, n=100, within and AUC\n" + r[r.arm.isin(["E_uni", "E_if", "E_if3", "E_km8", "E_kmnull8"])].groupby("arm")[["within", "auc"]].mean().round(4).to_string(), flush=True)


def main():
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    m, folds, Y, fam, only, keys, C, E = tcga()
    z = np.load(os.path.join(pf.OUTDIR, "tcga.npz"), allow_pickle=True)
    assert list(z["keys"]) == list(keys)
    tasks = lambda f: ip.tasks_in(Y, only, f)
    family = lambda t: ip.report_family(fam[t])
    mx, fx, Yx, Cx, Ex = sr386()
    zx = np.load(os.path.join(pf.OUTDIR, "sr386.npz"), allow_pickle=True)
    assert list(zx["keys"]) == list(mx.index)
    taskx = lambda f: list(Yx.columns)
    famx = lambda t: ev.FAMILY[t]
    if mode == "qc":
        checks(Y, tasks, family, folds, m.site.values, E, C, z, False, "TCGA")
        checks(Yx, taskx, famx, fx, mx.site.values, Ex, Cx, zx, True, "SR386")
        return
    both = {}
    rt = run(Y, tasks, family, folds, m.site.values, E, C, z, False, cv.SIZES, 8)
    rt.to_csv(os.path.join(OUT, "partition_tcga.tsv.gz"), sep="\t", index=False)
    reproduce(rt, "compartment_selection_aperio.tsv.gz", "within")
    seed_spread(rt, "within")
    both["TCGA"] = summarise(merge_seeds(rt), "within", "TCGA")
    rx = run(Yx, taskx, famx, fx, mx.site.values, Ex, Cx, zx, True, cv.SIZES, 8)
    rx.to_csv(os.path.join(OUT, "partition_sr386.tsv.gz"), sep="\t", index=False)
    reproduce(rx, "external_sr386_within.tsv.gz", "auc")
    seed_spread(rx, "auc")
    both["SR386"] = summarise(merge_seeds(rx), "auc", "SR386")
    verdict(both)


if __name__ == "__main__":
    main()
