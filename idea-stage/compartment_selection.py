#!/usr/bin/env python
"""Choosing the compartment reader per task from training labels alone. Protocol: SELECTION_PROTOCOL.md, fixed before any selector ran.

Patients, folds and draws are those of compartment_vs_embedding.py, so the fixed arms should reproduce it. Outputs hold task-level summaries only.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_site_check as cs
import cell_vs_embedding as cv
import compartment_vs_embedding as ce
import idea_pilot as ip

SEED, OUT, SIZES, REPS, ALPHAS = ip.SEED, cv.OUT, cv.SIZES, cv.REPS, ip.ALPHAS
BASE = ("all", "tum", "str", "imm", "oth", "ft", "fh")
LIB = {"E_uni": ("all",), "E_tum": ("tum",), "E_str": ("str",), "E_imm": ("imm",), "E_oth": ("oth",), "E_comp3": ("tum", "str", "oth"), "E_comp": ("tum", "str", "imm", "oth"), "E_if": ("tum", "str", "imm", "oth", "ft", "fh")}
SELECTORS = ("S_ev", "S_bma", "S_cv", "S_mk", "S_perm")
GRID = (0.0, 0.25, 1.0, 4.0)
PAIRS = (("S_ev", "E_if"), ("S_ev", "S_perm"), ("S_ev", "E_uni"), ("S_ev", "E_comp"), ("S_ev", "E_tum"), ("S_bma", "E_if"), ("S_cv", "E_if"), ("S_mk", "E_if"), ("S_mk", "E_uni"), ("Oracle", "E_if"), ("S_ev", "T3"))
REPRODUCE = ("E_uni", "E_tum", "E_comp", "E_comp3", "E_if")


def centre(K):
    return K - K.mean(0) - K.mean(1, keepdims=True) + K.mean()


def eig(Kc):
    scale = max(np.median(np.diag(Kc)), 1e-9)
    vals, vecs = np.linalg.eigh(Kc)
    return np.clip(vals, 0, None) / scale, vecs, scale


def ridge(e, yc):
    """ip.evidence_fit in the dual, so a block concatenation is a sum of kernels. Returns evidence and dual weights."""
    vals, vecs, scale = e
    p = vecs.T @ yc
    d = 1 + ALPHAS[:, None] * vals
    ev = -0.5 * len(yc) * np.log((p ** 2 / d).sum(1) / len(yc) + 1e-12) - 0.5 * np.log(d).sum(1)
    j = int(ev.argmax())
    return ev[j], vecs @ (p / d[j]) * ALPHAS[j] / scale


def predict(K, te, idx, c):
    k = K[np.ix_(te, idx)]
    return (k - k.mean(1, keepdims=True)) @ c


def fit(K, idx, te, y):
    ev, c = ridge(eig(centre(K[np.ix_(idx, idx)])), y - y.mean())
    return ev, predict(K, te, idx, c)


def kernels(E, C, train):
    Z = {"all": cv.scale_block(E, train), **{k: ce.block(C["comp"][:, j], train) for j, k in enumerate(("tum", "str", "imm", "oth"))}, "ft": ce.block(C["iface"][:, 0], train), "fh": ce.block(C["iface"][:, 1], train)}
    base = {k: v @ v.T for k, v in Z.items()}
    return base, {name: sum(base[b] for b in parts) for name, parts in LIB.items()}


def inner_cv(lib, idx, y, sites, rng):
    """Whole-site inner folds. Returns the reader with the best within-site out-of-fold AUC; ties go to the earlier reader."""
    u = rng.permutation(np.unique(sites[idx]))
    if len(u) < 2:
        return next(iter(lib))
    groups = np.array_split(u, min(5, len(u)))
    best, keep = -np.inf, None
    for name, K in lib.items():
        oof = np.zeros(len(idx))
        for g in groups:
            h = np.isin(sites[idx], g)
            oof[h] = fit(K, idx[~h], idx[h], y[~h])[1]
        a = roc_auc_score(y, cs.centred(oof, sites[idx]))
        if a > best:
            best, keep = a, name
    return keep


def multi_kernel(base, idx, te, y):
    """Coordinate ascent on block weights, by evidence."""
    Kc = {k: centre(base[k][np.ix_(idx, idx)]) for k in BASE}
    yc = y - y.mean()
    g = {k: 1.0 for k in BASE}
    total = sum(Kc.values())
    best = ridge(eig(total), yc)[0]
    for _ in range(2):
        for k in BASE:
            for v in GRID:
                if v == g[k] or (v == 0 and all(g[o] == 0 for o in BASE if o != k)):
                    continue
                cand = total + (v - g[k]) * Kc[k]
                ev = ridge(eig(cand), yc)[0]
                if ev > best:
                    best, total, g[k] = ev, cand, v
    K = sum(g[k] * base[k] for k in BASE)
    return predict(K, te, idx, ridge(eig(total), yc)[1]), g


def select(base, lib, idx, te, y, sites, rng):
    """{arm: (score, chosen reader, block weights)} from the n labels at idx only."""
    yc, perm = y - y.mean(), rng.permutation(y)
    perm = perm - perm.mean()
    scores, evs, null = {}, {}, {}
    for name, K in lib.items():
        e = eig(centre(K[np.ix_(idx, idx)]))
        evs[name], c = ridge(e, yc)
        null[name] = ridge(e, perm)[0]
        scores[name] = predict(K, te, idx, c)
    names = list(lib)
    v = np.array([evs[k] for k in names])
    p = np.exp(v - v.max())
    p /= p.sum()
    ev_pick, perm_pick = names[int(v.argmax())], names[int(np.argmax([null[k] for k in names]))]
    cv_pick = inner_cv(lib, idx, y, sites, rng)
    mk, g = multi_kernel(base, idx, te, y)
    out = {k: (s, None, None) for k, s in scores.items()}
    out.update(S_ev=(scores[ev_pick], ev_pick, None), S_perm=(scores[perm_pick], perm_pick, None), S_cv=(scores[cv_pick], cv_pick, None), S_bma=(sum(w * scores[k] for w, k in zip(p, names)), None, None), S_mk=(mk, None, g))
    return out


def run_budget(Y, fam, only, folds, sites, E, C):
    draws, rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
    rows = []
    arms = list(LIB) + list(SELECTORS)
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        base, lib = kernels(E, C, train)
        for t in ip.tasks_in(Y, only, f):
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            te_i = np.where(te)[0]
            head = dict(fold=int(f), family=ip.report_family(fam[t]), task=t)
            for n in SIZES:
                if len(pool) < n:
                    continue
                for rep in range(REPS):
                    idx = draws.choice(pool, n, replace=False)
                    b = dict(head, n=n, rep=rep)
                    if len(np.unique(lab[idx])) < 2:
                        rows += [dict(b, arm=a, auc=0.5, within=0.5, failed=1, choice=None) for a in arms]
                        continue
                    for a, (s, pick, g) in select(base, lib, idx, te_i, lab[idx] * 2 - 1, sites, rng).items():
                        rows.append(dict(b, arm=a, auc=roc_auc_score(lab[te], s), within=roc_auc_score(lab[te], cs.centred(s, sites[te])), failed=0, choice=pick, **({f"g_{k}": v for k, v in g.items()} if g else {})))
        print("fold", f, "rows", len(rows), flush=True)
    return pd.DataFrame(rows)


def checks(Y, fam, only, folds, sites, E, C):
    """Pre-run checks: the dual form against ip.evidence_fit, and shuffled training labels. Prints no task results."""
    rng = np.random.default_rng(SEED + 2)
    train, test = folds != 0, folds == 0
    base, lib = kernels(E, C, train)
    comp = ce.blocks(C["comp"], train)
    tasks = [t for t in ip.tasks_in(Y, only, 0) if (Y[t].values[test] == 1).sum() >= 8 and (Y[t].values[test] == 0).sum() >= 8]
    ev_gap, corr = [], []
    for t in tasks[:5]:
        lab = Y[t].values
        pool, te = np.where(train & ~np.isnan(lab))[0], np.where(test & ~np.isnan(lab))[0]
        idx = rng.choice(pool, 100, replace=False)
        y = lab[idx] * 2 - 1
        w, ev = ip.evidence_fit(comp[idx], y)
        ev2, s = fit(lib["E_comp"], idx, te, y)
        ev_gap.append(abs(ev - ev2))
        corr.append(np.corrcoef(comp[te] @ w, s)[0, 1])
    print("dual form against evidence_fit: largest evidence gap", float(max(ev_gap)), "smallest score correlation", float(min(corr)), flush=True)
    res = {a: [] for a in ("S_ev", "S_cv", "S_mk")}
    start, done = time.time(), 0
    for t in tasks:
        lab = Y[t].values
        pool = np.where(train & ~np.isnan(lab))[0]
        te = test & ~np.isnan(lab)
        for _ in range(3):
            idx = rng.choice(pool, 100, replace=False)
            y = rng.permutation(lab[idx]) * 2 - 1
            if len(np.unique(y)) < 2:
                continue
            out = select(base, lib, idx, np.where(te)[0], y, sites, rng)
            done += 1
            for a in res:
                res[a].append(roc_auc_score(lab[te], cs.centred(out[a][0], sites[te])))
    print("shuffled training labels, within-site AUC, n=100, draws", done, {a: round(float(np.mean(v)), 4) for a, v in res.items()})
    print("seconds per draw at n=100", round((time.time() - start) / max(done, 1), 3), flush=True)


def reproduce(r):
    """Fixed arms against the compartment run, same draws. Stops before any summary if they differ."""
    old = pd.read_csv(os.path.join(OUT, "compartment_vs_embedding_aperio.tsv.gz"), sep="\t")
    key = ["fold", "task", "n", "rep", "arm"]
    m = r[r.arm.isin(REPRODUCE)].merge(old[old.arm.isin(REPRODUCE)], on=key, suffixes=("", "_old"), how="outer", indicator=True)
    assert (m._merge == "both").all(), f"unmatched rows {(m._merge != 'both').sum()}"
    d = m.within - m.within_old
    fam = d.groupby([m.n, m.arm, m.family, m.task, m.fold]).mean().groupby(["n", "arm", "family", "task"]).mean().groupby(["n", "arm", "family"]).mean().groupby(["n", "arm"]).mean()
    share, top = float((d.abs() > 1e-6).mean()), float(fam.abs().max())
    print("fixed arms against the compartment run, rows", len(m), "share differing", round(share, 6), "largest row gap", round(float(d.abs().max()), 4), "largest family-balanced gap", top, flush=True)
    # Single-precision rounding can flip a near-tied prior scale, see SELECTION_PROTOCOL.md; anything larger is a real difference.
    assert share < 1e-3 and top < 1e-4, (share, top)
    return old[old.arm == "T3"]


def oracle(r):
    """Best fixed reader per task on test labels. An upper bound, not a method."""
    t = r[r.arm.isin(LIB)].groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "task"]).mean().unstack("arm")
    return t.max(axis=1), t.idxmax(axis=1)


def summarise(r, t3):
    boot = np.random.default_rng(SEED)
    all_rows = pd.concat([r, t3])
    wide = ce.family_means(all_rows, "within")
    best, best_arm = oracle(r)
    wide["Oracle"] = best.groupby(["n", "family"]).mean()
    shown = list(LIB) + list(SELECTORS) + ["Oracle", "T3"]
    print("\n===== within: family-balanced\n" + wide.groupby(level="n").mean()[shown].round(4).to_string())
    print("paired differences, family bootstrap")
    for a, b in PAIRS:
        for n, g in wide.groupby(level="n"):
            d = (g[a] - g[b]).dropna().values
            bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
            print(f"  {a:6s} - {b:6s} n={n:3d}: {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] over {len(d)} families")
    for a in ("S_ev", "S_cv", "S_mk"):
        print(f"\nshare of the upper bound reached by {a}, (arm - E_if) / (Oracle - E_if)\n" + (((wide[a] - wide["E_if"]).groupby("n").mean()) / ((wide["Oracle"] - wide["E_if"]).groupby("n").mean())).round(3).to_string())
    for n in (50, 100, 200):
        print(f"\nby family at n={n}\n" + wide.xs(n, level="n")[shown].round(3).to_string())
    print("\nS_ev - E_if by family\n" + (wide["S_ev"] - wide["E_if"]).unstack("n").round(3).to_string())
    print("\nleave one family out, S_ev - E_if")
    for n in (50, 100):
        d = (wide["S_ev"] - wide["E_if"]).xs(n, level="n")
        for fam in d.index:
            v = d.drop(fam).values
            bs = [boot.choice(v, len(v)).mean() for _ in range(2000)]
            print(f"  n={n:3d} without {fam:11s}: {v.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    ff = r.groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "fold"]).mean().unstack("arm")
    print("\nfold level: S_ev - E_if\n" + (ff["S_ev"] - ff["E_if"]).groupby(["n", "fold"]).mean().round(4).unstack("fold").to_string())
    ok = r[r.failed == 0]
    for a in ("S_ev", "S_cv", "S_perm"):
        c = ok[ok.arm == a]
        print(f"\n{a}: share of draws choosing each reader, by family, n=50 and n=100")
        for n in (50, 100):
            print(f"n={n}\n" + c[c.n == n].groupby("family").choice.value_counts(normalize=True).unstack().reindex(columns=list(LIB)).fillna(0).round(2).to_string())
        k = c.set_index(["n", "family", "task"]).index
        hit = c.choice.values == best_arm.reindex(k).values
        print(f"agreement with the per-task oracle reader, {a}\n" + pd.Series(hit).groupby(c.n.values).mean().round(3).to_string())
    g = [f"g_{k}" for k in BASE]
    mk = ok[ok.arm == "S_mk"]
    print("\nS_mk: mean block weight by family, n=100\n" + mk[mk.n == 100].groupby("family")[g].mean().round(2).to_string())
    print("\nfailed draws by n", r[r.arm == "E_uni"].groupby("n").failed.mean().round(3).to_dict())


def main():
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    if os.environ.get("SEL_SUMMARY_ONLY"):
        r = pd.read_csv(os.path.join(OUT, "compartment_selection_aperio.tsv.gz"), sep="\t")
        summarise(r, reproduce(r))
        return
    meta, E, _, _, _, keys = cv.load()
    C, _, _ = ce.load_compartments(keys)
    aperio = ~meta.site.isin(["AA", "AG"]).values
    m = meta[aperio]
    folds = ip.make_folds(m, 4, ())
    print(f"aperio: patients {len(m)}, sites {m.site.nunique()}, fold sizes {np.bincount(folds).tolist()}", flush=True)
    Y, fam, only = ip.build_tasks(m, folds)
    C = {k: v[aperio] for k, v in C.items()}
    if os.environ.get("SEL_QC_ONLY"):
        checks(Y, fam, only, folds, m.site.values, E[aperio], C)
        return
    r = run_budget(Y, fam, only, folds, m.site.values, E[aperio], C)
    r.to_csv(os.path.join(OUT, "compartment_selection_aperio.tsv.gz"), sep="\t", index=False)
    summarise(r, reproduce(r))


if __name__ == "__main__":
    main()
