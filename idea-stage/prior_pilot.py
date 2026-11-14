#!/usr/bin/env python
"""Task-coefficient covariance prior on E_if and E_if3. Protocol: PARTITION_PRIOR_PROTOCOL.md, item 2, fixed before any arm ran.

Source tasks give unit ridge weights. C is their family-balanced second moment scaled to trace d; the prior is rho*C + (1-rho)*I with rho fixed.
TCGA: source and support are the two halves of each fold's training sites. SR386: source is all of TCGA Aperio, draws are those of analysis A.
qc prints shuffled-label AUCs, spectra and kernel gaps only. Outputs hold task-level summaries only.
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
import external_validation as ev
import idea_pilot as ip
import partition_pilot as pp
import tile_selection as ts

SEED, OUT = ip.SEED, cv.OUT
RHO = 0.9
FAR = 0.2
D = 1536
IMMUNE = 2
SIZES_T, SIZES_X = (20, 50, 100), (20, 50, 100, 200)
ARMS = ("E_uni", "E_if", "E_if3", "B_if", "B_if3", "P_if", "P_if3", "PB_if", "PB_if3", "P_null", "P_pca", "P_unbal", "P_far")
PAIRS = (("P_if", "E_if"), ("P_if", "P_null"), ("P_if", "P_pca"), ("P_if3", "E_if3"), ("B_if", "E_if"), ("PB_if", "E_if"), ("P_null", "E_if"), ("P_pca", "E_if"), ("P_unbal", "E_if"), ("P_far", "E_if"), ("E_if3", "E_if"), ("E_if", "E_uni"))


def spaces(comp, iface, fit):
    Z = np.c_[ce.blocks(comp, fit), ce.blocks(iface, fit)]
    return dict(i=Z, i3=np.delete(Z, np.s_[IMMUNE * D:(IMMUNE + 1) * D], 1))


def unit_weights(Z, Y, ok_mask, tasks, sites=None, rng=None):
    """{task: unit ridge weight}. With rng, labels are shuffled within site. Tasks need 10 patients per class."""
    out = {}
    for t in tasks:
        ok = ok_mask & ~np.isnan(Y[t].values)
        y = Y[t].values[ok].copy()
        if min((y == 1).sum(), (y == 0).sum()) < 10:
            continue
        if rng is not None:
            for s in np.unique(sites[ok]):
                i = np.where(sites[ok] == s)[0]
                y[i] = rng.permutation(y[i])
        w = ip.evidence_fit(Z[ok], y * 2 - 1)[0]
        out[t] = w / (np.linalg.norm(w) + 1e-12)
    return out


def balance(names, famof, on=True):
    fams = [famof(t) for t in names]
    return np.array([1 / fams.count(g) / len(set(fams)) if on else 1 / len(names) for g in fams])


def spectrum(W, weight, d):
    U, S, _ = np.linalg.svd((W * np.sqrt(weight)[:, None]).T, full_matrices=False)
    keep = S > S[0] * 1e-8
    U, S = U[:, keep], S[keep]
    return U, (S ** 2) / (S ** 2).sum() * d


def block_scales(W, weight, nb):
    """Weighted share of squared weight in each block, mean one. Weights are unit length, so shares sum to one."""
    g = (weight[:, None, None] * W.reshape(len(W), nb, -1) ** 2).sum((0, 2))
    return g / g.sum() * nb


def kernel(Z, U, lam, rho, g=None, nb=None):
    """Z (rho*C + (1-rho)*S) Z', S the identity or a block-scale diagonal."""
    if g is None:
        base = Z @ Z.T
    else:
        parts = np.split(Z, nb, 1)
        base = sum(v * (p @ p.T) for v, p in zip(g, parts))
    ZU = Z @ U
    return rho * (ZU * lam) @ ZU.T + (1 - rho) * base


def explicit_check(Z, U, lam, rho):
    """The dual kernel against Z H, H the square root of the prior."""
    a = np.sqrt(rho * lam + 1 - rho) - np.sqrt(1 - rho)
    ZH = np.sqrt(1 - rho) * Z + ((Z @ U) * a) @ U.T
    return float(np.abs(ZH @ ZH.T - kernel(Z, U, lam, rho)).max() / np.abs(ZH @ ZH.T).max())


class Prior:
    """Kernels for one target-side feature set, from one set of source weights per space."""

    def __init__(self, source_Z, Y, src, tasks, famof, sites, rng):
        self.famof = famof
        self.W = {s: unit_weights(source_Z[s], Y, src, tasks) for s in ("i", "i3")}
        self.Wn = unit_weights(source_Z["i"], Y, src, tasks, sites, rng)
        X = source_Z["i"][src]
        _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        self.pcs = Vt.T

    def build(self, Z, hold_family, drop=()):
        """{arm: kernel} with one report family and any listed tasks held out."""
        out = {}
        for s, nb, tag in (("i", 6, "if"), ("i3", 5, "if3")):
            names = [t for t in self.W[s] if self.famof(t) != hold_family]
            W = np.stack([self.W[s][t] for t in names])
            wt = balance(names, self.famof)
            U, lam = spectrum(W, wt, W.shape[1])
            g = block_scales(W, wt, nb)
            parts = np.split(Z[s], nb, 1)
            out[f"B_{tag}"] = sum(v * (p @ p.T) for v, p in zip(g, parts))
            out[f"P_{tag}"] = kernel(Z[s], U, lam, RHO)
            out[f"PB_{tag}"] = kernel(Z[s], U, lam, RHO, g, nb)
            if s == "i":
                out["P_pca"] = kernel(Z[s], self.pcs[:, :len(lam)], lam, RHO)
                Uu, lu = spectrum(W, balance(names, self.famof, False), W.shape[1])
                out["P_unbal"] = kernel(Z[s], Uu, lu, RHO)
                nm = [t for t in self.Wn if self.famof(t) != hold_family]
                Un, ln = spectrum(np.stack([self.Wn[t] for t in nm]), balance(nm, self.famof), W.shape[1])
                out["P_null"] = kernel(Z[s], Un, ln, RHO)
        return out

    def far(self, Z, hold_family, related):
        names = [t for t in self.W["i"] if self.famof(t) != hold_family and t not in related]
        W = np.stack([self.W["i"][t] for t in names])
        U, lam = spectrum(W, balance(names, self.famof), W.shape[1])
        return kernel(Z["i"], U, lam, RHO), len(names)


def related_tasks(y_target, Y, mask, names):
    """Source tasks with |r| at or above FAR against the target labels on source patients."""
    out = set()
    for t in names:
        ok = mask & ~np.isnan(y_target) & ~np.isnan(Y[t].values)
        if ok.sum() >= 20 and y_target[ok].std() > 0 and Y[t].values[ok].std() > 0 and abs(np.corrcoef(y_target[ok], Y[t].values[ok])[0, 1]) >= FAR:
            out.add(t)
    return out


def fixed_kernels(Z, E, train):
    e = cv.scale_block(E, train)
    return dict(E_uni=e @ e.T, E_if=Z["i"] @ Z["i"].T, E_if3=Z["i3"] @ Z["i3"].T)


def fit_rows(K, b, lab, idx, te_i, y, sites):
    rows = []
    te = lab[te_i]
    for a, M in K.items():
        s = sel.fit(M, idx, te_i, y)[1]
        rows.append(dict(b, arm=a, failed=0, auc=roc_auc_score(te, s), within=roc_auc_score(te, cs.centred(s, sites[te_i]))))
    return rows


def run_tcga(m, folds, Y, fam, only, C, E, role, shuffle=None, sizes=SIZES_T, reps=cv.REPS):
    draws = np.random.default_rng(SEED)
    sites = m.site.values
    famof = lambda t: ip.report_family(fam[t])
    rows, far_n = [], []
    for f in np.unique(folds):
        f = int(f)
        train, test, src, sup = folds != f, folds == f, role[f] == 0, role[f] == 1
        Z = spaces(C["comp"], C["iface"], train)
        tasks = ip.tasks_in(Y, only, f)
        prior = Prior(Z, Y, src, tasks, famof, sites, np.random.default_rng(SEED + 50 + f))
        fix, cache = fixed_kernels(Z, E, train), {}
        print(f"fold {f}: source tasks {len(prior.W['i'])}, spectrum participation ratio", spectrum_stats(prior, famof), flush=True)
        for t in tasks:
            lab = Y[t].values
            pool = np.where(sup & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            te_i = np.where(te)[0]
            hold = famof(t)
            if hold not in cache:
                cache[hold] = prior.build(Z, hold)
            P_far, nf = prior.far(Z, hold, related_tasks(lab, Y, src, list(prior.W["i"])))
            far_n.append(nf)
            K = dict(fix, **cache[hold], P_far=P_far)
            for n in sizes:
                if len(pool) < n:
                    continue
                for rep in range(cv.REPS):
                    idx = draws.choice(pool, n, replace=False)
                    if rep >= reps:
                        continue
                    b = dict(fold=f, family=hold, task=t, n=n, rep=rep)
                    y = lab[idx] if shuffle is None else shuffle.permutation(lab[idx])
                    if len(np.unique(y)) < 2:
                        rows += [dict(b, arm=a, auc=0.5, within=0.5, failed=1) for a in K]
                        continue
                    rows += fit_rows(K, b, lab, idx, te_i, y * 2 - 1, sites)
        print("fold", f, "rows", len(rows), flush=True)
    print("P_far source tasks left, quantiles", pd.Series(far_n).describe().round(1).to_dict(), flush=True)
    return pd.DataFrame(rows)


def spectrum_stats(prior, famof):
    names = list(prior.W["i"])
    _, lam = spectrum(np.stack([prior.W["i"][t] for t in names]), balance(names, famof), D * 6)
    p = lam / lam.sum()
    return round(float(1 / (p ** 2).sum()), 2), "top share", round(float(p[0]), 3)


def run_sr386(m, Yt, famt, only, Ct, sites_t, analog, mx, fx, Yx, Cx, Ex, shuffle=None, sizes=SIZES_X, reps=cv.REPS):
    draws = np.random.default_rng(SEED)
    sites = mx.site.values
    famof = lambda t: ip.report_family(famt[t])
    all_t = np.ones(len(m), bool)
    Zt = spaces(Ct["comp"], Ct["iface"], all_t)
    tasks = ip.tasks_in(Yt, only, 0)
    prior = Prior(Zt, Yt, all_t, tasks, famof, sites_t, np.random.default_rng(SEED + 60))
    print("TCGA source tasks", len(prior.W["i"]), "spectrum participation ratio", spectrum_stats(prior, famof), flush=True)
    rows = []
    for f in np.unique(fx):
        train, test = fx != f, fx == f
        Z = spaces(Cx["comp"], Cx["iface"], train)
        fix, cache = fixed_kernels(Z, Ex, train), {}
        for t in Yx.columns:
            lab = Yx[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            te_i = np.where(te)[0]
            hold = ev.FAMILY[t]
            if hold not in cache:
                cache[hold] = prior.build(Z, hold)
            K = dict(fix, **cache[hold])
            if t in analog:
                K["P_far"] = prior.far(Z, hold, related_tasks(analog[t].values, Yt, all_t, list(prior.W["i"])))[0]
            for n in sizes:
                if len(pool) < n:
                    continue
                for rep in range(cv.REPS):
                    idx = draws.choice(pool, n, replace=False)
                    if rep >= reps:
                        continue
                    b = dict(fold=int(f), family=hold, task=t, n=n, rep=rep)
                    y = lab[idx] if shuffle is None else shuffle.permutation(lab[idx])
                    if len(np.unique(y)) < 2:
                        rows += [dict(b, arm=a, auc=0.5, within=0.5, failed=1) for a in K]
                        continue
                    rows += fit_rows(K, b, lab, idx, te_i, y * 2 - 1, sites)
        print("fold", f, "rows", len(rows), flush=True)
    return pd.DataFrame(rows)


def checks(setup_t, setup_x):
    m, folds, Y, fam, only, _, C, E, role = setup_t
    sites = m.site.values
    famof = lambda t: ip.report_family(fam[t])
    for f, r in role.items():
        g = {k: set(sites[r == k]) for k in (0, 1, -1)}
        print(f"check 2, fold {f}: site overlap source/support {len(g[0] & g[1])}, source/test {len(g[0] & g[-1])}, support/test {len(g[1] & g[-1])}", flush=True)
    train = folds != 0
    Z = spaces(C["comp"], C["iface"], train)
    names = ip.tasks_in(Y, only, 0)
    W = unit_weights(Z["i"], Y, role[0] == 0, names[:12])
    n = list(W)
    U, lam = spectrum(np.stack([W[t] for t in n]), balance(n, famof), Z["i"].shape[1])
    print("check 4: largest relative gap, dual kernel against Z H", explicit_check(Z["i"], U, lam, RHO), "; rho 0 against the E_if kernel", float(np.abs(kernel(Z["i"], U, lam, 0.0) - Z["i"] @ Z["i"].T).max()), flush=True)
    a = np.array(lam).sum() / Z["i"].shape[1]
    print("trace of C over d", round(float(a), 6), flush=True)
    r = run_tcga(m, folds, Y, fam, only, C, E, role, shuffle=np.random.default_rng(SEED + 2), sizes=(50,), reps=2)
    print("check 3, TCGA, shuffled support labels, n=50, within and AUC\n" + r[r.failed == 0].groupby("arm")[["within", "auc"]].mean().round(4).to_string(), flush=True)
    mx, fx, Yx, Cx, Ex, Ys = setup_x
    x = run_sr386(m, Y, fam, only, C, sites, Ys, mx, fx, Yx, Cx, Ex, shuffle=np.random.default_rng(SEED + 3), sizes=(50,), reps=2)
    print("check 3, SR386, shuffled training labels, n=50, AUC\n" + x[x.failed == 0].groupby("arm").auc.mean().round(4).to_string(), flush=True)


def lobf(wide, a, b, n):
    d = (wide[a] - wide[b]).xs(n, level="n").dropna()
    return float(d.drop(d.idxmax()).mean())


def tier(wide, res, ns):
    best = wide[["P_if", "P_if3"]].max(axis=1) * 0
    gate = {}
    for n in ns:
        m, lo, hi = res[("P_if", "E_if", n)]
        lv = wide.xs(n, level="n").mean()
        gate[n] = dict(gain=m, lo=lo, hi=hi, null=res[("P_if", "P_null", n)][0], lobf=lobf(wide, "P_if", "E_if", n), best=max(lv.P_if, lv.P_if3) - max(lv.E_if, lv.E_if3))
    if all(g["gain"] >= .01 and g["lo"] > 0 and g["null"] >= .01 and g["lobf"] >= .005 and g["best"] >= .01 for g in gate.values()):
        v = "pass"
    elif all(g["gain"] <= -.01 and g["hi"] < 0 for g in gate.values()):
        v = "harmful"
    elif all(g["gain"] < .01 for g in gate.values()):
        v = "not reached"
    else:
        v = "cannot separate"
    return v, {n: {k: round(x, 4) for k, x in g.items()} for n, g in gate.items()}


def summarise(r, kind, title):
    w = ce.family_means(r[r.family != "survival"], kind)
    print(f"\n===== {title}: {kind}, family-balanced\n" + w.groupby(level="n").mean().reindex(columns=list(ARMS)).round(4).to_string())
    res = pp.diffs(w, PAIRS, title)
    print("\nby family, P_if - E_if\n" + (w["P_if"] - w["E_if"]).unstack("n").round(3).to_string())
    print("\nby family, P_far - E_if\n" + (w["P_far"] - w["E_if"]).unstack("n").round(3).to_string())
    print("\nfamily median, P_if - E_if", (w["P_if"] - w["E_if"]).groupby(level="n").median().round(4).to_dict())
    print("\nP_far - E_if, mean", (w["P_far"] - w["E_if"]).groupby(level="n").mean().round(4).to_dict())
    ff = r[r.family != "survival"].groupby(["n", "arm", "family", "task", "fold"])[kind].mean().groupby(["n", "arm", "family", "fold"]).mean().unstack("arm")
    print("\nfold level, P_if - E_if\n" + (ff["P_if"] - ff["E_if"]).groupby(["n", "fold"]).mean().round(4).unstack("fold").to_string())
    t = r[r.family != "survival"].groupby(["n", "arm", "family", "task", "fold"])[kind].mean().groupby(["n", "arm", "family", "task"]).mean().unstack("arm")
    print("\ntask level, P_if - E_if\n" + (t["P_if"] - t["E_if"]).unstack("n").round(3).to_string())
    return {"n=20": tier(w, res, (20,)), "n=50,100": tier(w, res, (50, 100))}


def main():
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    setup_t = ts.setup()
    m, folds, Y, fam, only, _, C, E, role = setup_t
    mx, fx, Yx, Cx, Ex = pp.sr386()
    Ys = ev.static_tasks(m.index)
    if mode == "qc":
        return checks(setup_t, (mx, fx, Yx, Cx, Ex, Ys))
    rt = run_tcga(m, folds, Y, fam, only, C, E, role)
    rt.to_csv(os.path.join(OUT, "prior_tcga.tsv.gz"), sep="\t", index=False)
    vt = summarise(rt, "within", "TCGA")
    rx = run_sr386(m, Y, fam, only, C, m.site.values, Ys, mx, fx, Yx, Cx, Ex)
    rx.to_csv(os.path.join(OUT, "prior_sr386.tsv.gz"), sep="\t", index=False)
    pp.reproduce(rx, "external_sr386_within.tsv.gz", "auc")
    vx = summarise(rx, "auc", "SR386")
    print("\nITEM 2")
    for tier_name in vt:
        print(f"{tier_name}: TCGA {vt[tier_name][0]} {vt[tier_name][1]}\n          SR386 {vx[tier_name][0]} {vx[tier_name][1]}")


if __name__ == "__main__":
    main()
