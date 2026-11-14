#!/usr/bin/env python
"""Composition mechanism and unified readout (STRUCTURED_READOUT_PROTOCOL.md, part A). Compute node only; summaries only.

Modes: fit (scores for all arms, saved per setting), report (crossed bootstrap, tables).
Arms per encoder:
  E_uni, E_used, E_std, E_comp                 as in composition.py
  E_stdU, E_stdR1, E_stdR2, E_tum              reference sensitivity (uniform, two random references, tumour only)
  E_used_swap, E_used_str4, E_used_tum4        test-time composition shift (fit unchanged)
  E_used_sc, E_used_screv                      label-correlated composition in training; natural and reversed test
  E_mix                                        unified readout, kernel (1 - rho) K_std + rho K_comp, rho by evidence
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_vs_embedding as cv
import compartment_selection as sel
import compartment_vs_embedding as ce
import composition as cp
import method_benchmark as mb
import review_r1 as r1

bs, ENCS = mb.bs, mb.ENCS
NS, SETTINGS, B = (50, 100), cp.SETTINGS, 2000
SEED = mb.SEED + 2100
OUT = os.path.join(mb.MB, "scores")
RES = os.path.join(mb.ROOT, "results/structured")
RHO = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
TILT = 4.0
REFS = {"E_stdU": np.ones(4) / 4, "E_stdR1": np.random.default_rng(20261113).dirichlet(np.ones(4)), "E_stdR2": np.random.default_rng(20261114).dirichlet(np.ones(4))}
SHIFT = ("E_used_swap", "E_used_str4", "E_used_tum4")


def tilt(w, k):
    v = np.ones(w.shape[1])
    v[k] = TILT
    w2 = w * v
    return w2 / np.maximum(w2.sum(1, keepdims=True), 1e-12)


def prep(d, train, rng):
    """Kernels for the label-free arms, plus what the label-dependent arm needs."""
    m = cp.filled(d["mu"], train)
    w = d["bt"] / np.maximum(d["bt"].sum(1, keepdims=True), 1)
    pool = lambda ww: np.einsum("nk,nkd->nd", ww, m)
    used = pool(w)
    pbar = w[train].mean(0)
    rep = {"E_uni": d["E"], "E_used": used, "E_std": np.einsum("k,nkd->nd", pbar / pbar.sum(), m)}
    rep.update({a: np.einsum("k,nkd->nd", r, m) for a, r in REFS.items()})
    test = np.where(~train)[0]
    ws = w.copy()
    ws[test] = w[rng.permutation(test)]
    wstr, wtum = w.copy(), w.copy()
    wstr[test], wtum[test] = tilt(w[test], 1), tilt(w[test], 0)
    mu_u, sd_u = used[train].mean(0), used[train].std(0).mean() + 1e-9
    Zs = {a: cv.scale_block(Z, train) for a, Z in rep.items()}
    # shifted test rows are scaled with the unshifted training statistics
    Zs.update({a: (pool(ww) - mu_u) / sd_u for a, ww in (("E_used_swap", ws), ("E_used_str4", wstr), ("E_used_tum4", wtum))})
    K = {a: Z @ Z.T for a, Z in Zs.items()}
    Zt = ce.block(d["mu"][:, 0], train)
    K["E_tum"] = Zt @ Zt.T
    K["E_comp"] = sum(z @ z.T for z in (ce.block(d["mu"][:, j], train) for j in range(4)))
    tr = np.where(train)[0]
    norm = lambda M: M / max(np.mean(np.diag(M)[tr]), 1e-12)
    return dict(K=K, Ks=norm(K["E_std"]), Kc=norm(K["E_comp"]), m=m, w=w, mu_u=mu_u, sd_u=sd_u)


def shortcut(P, idx, te, y, y_te):
    """Training positives tilted to tumour, negatives to stroma; test natural and reversed."""
    n = len(idx)
    rows = np.r_[idx, te]
    w = P["w"][rows].copy()
    w[:n][y == 1], w[:n][y == 0] = tilt(P["w"][idx][y == 1], 0), tilt(P["w"][idx][y == 0], 1)
    out = []
    for rev in (False, True):
        if rev:
            wt = P["w"][te]
            w[n:][y_te == 1], w[n:][y_te == 0] = tilt(wt[y_te == 1], 1), tilt(wt[y_te == 0], 0)
        Z = (np.einsum("nk,nkd->nd", w, P["m"][rows]) - P["mu_u"]) / P["sd_u"]
        out.append(sel.fit(Z @ Z.T, np.arange(n), np.arange(n, len(rows)), y * 2 - 1)[1])
    return out


def fit_setting(setting, data_of_c):
    rng = np.random.default_rng(SEED + SETTINGS.index(setting))
    plan = [d for d in mb.load_plan(setting) if d["idx"] is not None and d["n"] in NS]
    te_of, Yx, _ = r1.context(setting)
    scores, rho, disp = {}, [], []
    if "_to_" in setting:
        x = setting.split("_to_")[1]
        Ytr = mb.setup("tcga")[1]
        off = len(Ytr)
        train = np.r_[np.ones(off, bool), np.zeros(len(data_of_c[x][0]), bool)]
        data = {e: cp.join(data_of_c["tcga"][1][e], data_of_c[x][1][e]) for e in ENCS}
        folds = None
    else:
        _, Ytr, folds = mb.setup(setting)
        off, data = 0, data_of_c[setting][1]
    cur, P = None, None
    for d in plan:
        if P is None or (folds is not None and cur != d["fold"]):
            tr = train if folds is None else folds != d["fold"]
            P = {e: prep(data[e], tr, rng) for e in ENCS}
            cur = d["fold"]
        idx, te = d["idx"], d["te"] + off
        y = Ytr[d["task"]].values[idx].astype(int)
        y_te = Yx[d["task"]].values[d["te"]].astype(int)
        key = (d["fold"] if folds is not None else 0, d["task"], d["n"], d["rep"])
        for e in ENCS:
            p = P[e]
            for a, M in p["K"].items():
                scores[(f"{e}|{a}", *key)] = sel.fit(M, idx, te, y * 2 - 1)[1]
            best = (-np.inf, None, None)
            for r in RHO:
                ev, s = sel.fit((1 - r) * p["Ks"] + r * p["Kc"], idx, te, y * 2 - 1)
                if ev > best[0]:
                    best = (ev, s, r)
            scores[(f"{e}|E_mix", *key)] = best[1]
            rho.append(dict(setting=setting, fm=e, task=d["task"], n=d["n"], rho=best[2]))
            s_nat, s_rev = shortcut(p, idx, te, y, y_te)
            scores[(f"{e}|E_used_sc", *key)], scores[(f"{e}|E_used_screv", *key)] = s_nat, s_rev
            s0 = scores[(f"{e}|E_used", *key)]
            for a in SHIFT:
                s1 = scores[(f"{e}|{a}", *key)]
                disp.append(dict(setting=setting, fm=e, arm=a, n=d["n"], rms=float(np.sqrt(np.mean((s1 - s0) ** 2)) / (np.std(s0) + 1e-12)), r=float(np.corrcoef(s0, s1)[0, 1])))
    return scores, pd.DataFrame(rho), pd.DataFrame(disp)


def fit(_):
    os.makedirs(RES, exist_ok=True)
    data_of_c = {c: cp.data_of(c) for c in ("tcga", "sr386")}
    print("references", {k: np.round(v, 3).tolist() for k, v in REFS.items()}, flush=True)
    for s in SETTINGS:
        sc, rho, disp = fit_setting(s, data_of_c)
        with open(os.path.join(OUT, f"structured_{s}.pkl"), "wb") as f:
            pickle.dump(sc, f)
        rho.to_csv(os.path.join(RES, f"rho_{s}.csv"), index=False)
        disp.to_csv(os.path.join(RES, f"disp_{s}.csv"), index=False)
        old = r1.all_scores(s)
        gaps = [np.abs(np.asarray(v, float) - np.asarray(old[k], float)).max() for k, v in sc.items() if k[0].endswith("|E_uni") and k in old]
        print(s, "scores", len(sc), "; E_uni recomputed vs stored, max abs gap", f"{max(gaps):.2e}" if gaps else "n/a", flush=True)


def mean5(a, b):
    return [(f"{e}|{a}", f"{e}|{b}") for e in ENCS]


def report(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 1000)
    arms_all = ["E_uni", "E_used", "E_std", "E_comp", "E_tum", "E_mix", "E_used_sc", "E_used_screv", *REFS, *SHIFT]
    arms = [f"{e}|{a}" for e in ENCS for a in arms_all]
    est, reps, scs = {}, {}, {}
    for j, s in enumerate(SETTINGS):
        with open(os.path.join(OUT, f"structured_{s}.pkl"), "rb") as f:
            scs[s] = pickle.load(f)
        cr = r1.crossed(s, scs[s], arms, NS)
        est[s], reps[s] = cr.estimate(), cr.replicates(B, SEED + 50 + j)
    rows = [dict(setting=s, arm=a, n=n, AUC=round(float(np.mean([est[s][(f"{e}|{a}", n)] for e in ENCS])), 4)) for s in SETTINGS for a in arms_all for n in NS]
    absol = pd.DataFrame(rows).pivot_table(index="arm", columns=["setting", "n"], values="AUC").loc[arms_all]
    print("Task-averaged AUC, encoder mean\n" + absol.to_string(), flush=True)
    absol.to_csv(os.path.join(RES, "auc_encoder_mean.csv"))

    def fam(title, pairs, note):
        pt, bt = {}, [dict() for _ in range(B)]
        for s in SETTINGS:
            pt.update({(c, s, n): v for (c, n), v in r1.contrast(est[s], pairs, NS).items()})
            for b in range(B):
                bt[b].update({(c, s, n): v for (c, n), v in r1.contrast(reps[s][b], pairs, NS).items()})
        iv = r1.boot_table(pt, bt, title, note)
        return pd.DataFrame([dict(family=title, contrast=k[0], setting=k[1], n=k[2], est=pt[k], lo=iv[k][0], hi=iv[k][1]) for k in pt])

    out = [
        fam("1. Reference sensitivity", {**{f"{a}-E_used": mean5(a, "E_used") for a in ("E_std", *REFS, "E_tum")}, **{f"{a}-E_std": mean5(a, "E_std") for a in (*REFS, "E_tum")}}, "encoder means"),
        fam("2. Test-time composition shift (AUC change of the slide mean over tissue tiles)", {f"{a}-E_used": mean5(a, "E_used") for a in SHIFT}, "encoder means"),
        fam("3. Label-correlated composition in training", {"sc-E_used": mean5("E_used_sc", "E_used"), "screv-E_used": mean5("E_used_screv", "E_used"), "E_std-sc": mean5("E_std", "E_used_sc"), "E_std-screv": mean5("E_std", "E_used_screv")}, "encoder means"),
        fam("4. Unified readout", {"mix-comp": mean5("E_mix", "E_comp"), "mix-std": mean5("E_mix", "E_std"), "mix-uni": mean5("E_mix", "E_uni"), "comp-std": mean5("E_comp", "E_std")}, "encoder means"),
    ]
    pd.concat(out).to_csv(os.path.join(RES, "contrasts.csv"), index=False, float_format="%.5f")
    per_fm = {f"{e}:mix-comp": (f"{e}|E_mix", f"{e}|E_comp") for e in ENCS}
    per_fm.update({f"{e}:mix-std": (f"{e}|E_mix", f"{e}|E_std") for e in ENCS})
    fam("4b. Unified readout per encoder", per_fm, "per encoder").to_csv(os.path.join(RES, "mix_per_fm.csv"), index=False, float_format="%.5f")

    rho = pd.concat([pd.read_csv(os.path.join(RES, f"rho_{s}.csv")) for s in SETTINGS])
    print("\nSelected rho (share of weight on tissue-specific coefficients): mean by setting and n\n" + rho.groupby(["setting", "n"]).rho.agg(["mean", "median", lambda v: (v == 0).mean(), lambda v: (v == 1).mean()]).round(3).to_string())
    print("\nmean rho by setting and task (both n)\n" + rho.groupby(["setting", "task"]).rho.mean().unstack("setting").round(3).to_string())
    print("\nmean rho by setting and encoder\n" + rho.groupby(["setting", "fm"]).rho.mean().unstack("setting").round(3).to_string())
    disp = pd.concat([pd.read_csv(os.path.join(RES, f"disp_{s}.csv")) for s in SETTINGS])
    print("\nScore displacement under test-time shift: RMS change / SD of scores, and correlation with unshifted scores\n" + disp.groupby(["setting", "arm"])[["rms", "r"]].mean().round(3).to_string(), flush=True)

    # 5. task level: standardisation and coefficient steps, and what tissue fractions alone predict
    rows = []
    for j, s in enumerate(SETTINGS):
        te_of, _, _ = r1.context(s)
        with open(os.path.join(OUT, f"composition_{s}.pkl"), "rb") as f:
            frac = {k: v for k, v in pickle.load(f).items() if k[0].endswith("|E_frac")}
        sc = {**scs[s], **frac}
        for t in sorted({t for (_, t) in te_of}):
            a5 = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_used", "E_std", "E_comp", "E_mix", "E_frac")]
            e_ = r1.crossed(s, sc, a5, NS, tasks={t}).estimate()
            for n in NS:
                g = lambda a: float(np.mean([e_[(f"{e}|{a}", n)] for e in ENCS]))
                rows.append(dict(setting=s, task=t, n=n, mean_auc=g("E_uni"), frac_auc=g("E_frac"), selection=g("E_used") - g("E_uni"), standardisation=g("E_std") - g("E_used"),
                                 coefficients=g("E_comp") - g("E_std"), total=g("E_comp") - g("E_uni"), mix_minus_comp=g("E_mix") - g("E_comp")))
    t5 = pd.DataFrame(rows)
    t5.to_csv(os.path.join(RES, "task_level.csv"), index=False, float_format="%.5f")
    print("\n5. Task level (encoder mean)\n" + t5.round(3).to_string(index=False))
    for s in SETTINGS:
        g = t5[t5.setting == s]
        print(f"{s}: Spearman across task-budget cells, |frac AUC - .5| vs standardisation step: {g.assign(d=(g.frac_auc - .5).abs())[['d', 'standardisation']].corr(method='spearman').iloc[0, 1]:.2f}; cells {len(g)}", flush=True)


if __name__ == "__main__":
    {"fit": fit, "report": report}[sys.argv[1]](None)
