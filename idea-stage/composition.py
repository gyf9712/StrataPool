#!/usr/bin/env python
"""COMPOSITION_PROTOCOL.md: composition decomposition (E_uni -> E_used -> E_std -> E_comp) and composition controls.

check    label-free diagnostics (composition variance share, composition R^2 of leading PCs, share SDs) for TCGA, SR386, CPTAC,
         array checks, spot check of E_used against tiles, synthetic check of E_std. Prints before any score exists. CPU.
readout  scores of all arms on the saved benchmark plan (n = 50, 100; TCGA, SR386, TCGA -> SR386), plus a shuffled-label sanity run.
report   24-contrast primary family (5-FM means of D1..D4), per-FM secondary families, single-arm AUCs, MCSE, chain identity.
Outputs hold summaries only; scores stay on HPC.
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402
import compartment_vs_embedding as ce  # noqa: E402

fb, sel, cv, cf, hq, fx = mb.fb, mb.sel, mb.cv, mb.cf, mb.hq, mb.fx
ENCS = mb.ENCS
SETTINGS = ("tcga", "sr386", "tcga_to_sr386")
NS = (50, 100)
SEED = mb.SEED + 900
B = 2000
OUT = os.path.join(mb.MB, "scores")
ARMS = ("E_uni", "E_used", "E_std", "E_resid", "E_comp", "E_frac", "E_uni+frac", "E_comp+frac", "E_miss")
CHAIN = {"D1_used-uni": ("E_used", "E_uni"), "D2_std-used": ("E_std", "E_used"), "D3_comp-std": ("E_comp", "E_std"), "D4_comp-(uni+frac)": ("E_comp", "E_uni+frac")}
SECOND = {"D5_resid-uni": ("E_resid", "E_uni"), "compfrac-comp": ("E_comp+frac", "E_comp"), "total_comp-uni": ("E_comp", "E_uni")}


# ---------- data ----------

def data_of(cohort):
    """Per FM: E (all-tile mean), mu (n, 4, d) group means with NaN below MIN_TILES, bt (n, 4) group tile counts, shares (n, 5), ind (n, 6)."""
    names = mb.names_of(cohort)
    out = {}
    for e in ENCS:
        E, C, bt, it = r1.native(e, cohort, names)
        z = np.load(fb.path(e, cohort), allow_pickle=True)
        pos = {str(n): i for i, n in enumerate(z["names"])}
        counts = z["counts"][np.array([pos[n] for n in names])].astype(float)
        gmap = hq.group_map(fb.head_of(e))
        assert len(gmap) == counts.shape[1], (e, cohort, len(gmap), counts.shape)
        g5 = np.stack([counts[:, gmap == k].sum(1) for k in range(5)], 1)
        shares = g5 / np.maximum(g5.sum(1, keepdims=True), 1)
        ind = np.c_[bt >= cf.MIN_TILES, it >= cf.MIN_TILES].astype(float)
        out[e] = dict(E=E, mu=C["comp"].astype(np.float64), bt=bt.astype(float), shares=shares, ind=ind, C=C)
    return names, out


def join(a, b):
    return {k: (np.concatenate([a[k], b[k]]) if not isinstance(a[k], dict) else {j: np.concatenate([a[k][j], b[k][j]]) for j in a[k]}) for k in a}


def filled(mu, ref):
    """Group means with missing groups replaced by the mean of that group over the reference patients."""
    m = mu.copy()
    fill = np.nanmean(mu[ref], 0)  # (4, d)
    miss = ~np.isfinite(m).all(-1)
    for k in range(m.shape[1]):
        m[miss[:, k], k] = fill[k]
    return m


def pooled(d, ref):
    """E_used and E_std, with the reference patients defining the fill values and the standard composition."""
    m = filled(d["mu"], ref)
    w = d["bt"] / np.maximum(d["bt"].sum(1, keepdims=True), 1)
    used = np.einsum("nk,nkd->nd", w, m)
    pbar = w[ref].mean(0)
    std = np.einsum("k,nkd->nd", pbar / pbar.sum(), m)
    return used, std, w, pbar


def resid(E, shares, ref):
    X = np.c_[np.ones(len(E)), shares[:, :4]]
    beta, *_ = np.linalg.lstsq(X[ref], E[ref], rcond=None)
    return E - X @ beta


def kernels(d, train):
    sb = lambda Z: cv.scale_block(Z, train)
    used, std, _, _ = pooled(d, train)
    Zu, Zf = sb(d["E"]), sb(d["shares"])
    Zc = [ce.block(d["mu"][:, j], train) for j in range(4)]
    Kcomp = sum(z @ z.T for z in Zc)
    Ku, Kf = Zu @ Zu.T, Zf @ Zf.T
    K = {"E_uni": Ku, "E_comp": Kcomp, "E_frac": Kf, "E_uni+frac": Ku + Kf, "E_comp+frac": Kcomp + Kf}
    for name, Z in (("E_used", used), ("E_std", std), ("E_resid", resid(d["E"], d["shares"], train)), ("E_miss", d["ind"])):
        Zs = sb(Z)
        K[name] = Zs @ Zs.T
    return K


# ---------- check ----------

def diagnostics(cohort, names, data):
    rows = []
    allp = np.ones(len(names), bool)
    for e in ENCS:
        d = data[e]
        used, std, w, pbar = pooled(d, allp)
        tr = lambda Z: float(((Z - Z.mean(0)) ** 2).sum() / (len(Z) - 1))
        cvs = tr(used - std) / tr(used)
        r = dict(cohort=cohort, fm=e, patients=len(names), CVS=round(cvs, 3))
        for tag, Z in (("uni", d["E"]), ("used", used)):
            Zc = Z - Z.mean(0)
            U, S, _ = np.linalg.svd(Zc, full_matrices=False)
            var = S ** 2 / (S ** 2).sum()
            pcs = U[:, :5] * S[:5]
            X = np.c_[np.ones(len(Z)), d["shares"][:, :4]]
            fit = X @ np.linalg.lstsq(X, pcs, rcond=None)[0]
            r2 = 1 - ((pcs - fit) ** 2).sum(0) / ((pcs - pcs.mean(0)) ** 2).sum(0)
            r[f"{tag}_top5_var"] = round(float(var[:5].sum()), 3)
            r[f"{tag}_R2_pc1..5"] = tuple(np.round(r2, 2))
            r[f"{tag}_R2_top5_wtd"] = round(float((r2 * var[:5]).sum() / var[:5].sum()), 3)
        r["share_sd_mean"] = round(float(d["shares"].std(0).mean()), 3)
        r.update({f"med_{g}": round(float(np.median(d["shares"][:, k])), 3) for k, g in enumerate(hq.GROUPS)})
        r["missing_groups"] = tuple(np.round((d["bt"] < cf.MIN_TILES).mean(0), 3))
        rows.append(r)
    return rows


def spot_check(cohort, data, names, k=2):
    e = ENCS[0]
    head = fb.head_of(e)
    pos = {n: i for i, n in enumerate(names)}
    d = data[e]
    used, _, _, _ = pooled(d, np.ones(len(names), bool))
    done = 0
    for r in fx.slides(cohort).itertuples():
        pid = hq.pid_of(cohort, r.slide_key)
        if pid not in pos or (d["bt"][pos[pid]] < cf.MIN_TILES).any():
            continue
        try:
            x = hq.read(e, r.slide_key)[0]
        except (OSError, KeyError, AssertionError) as err:
            print("spot check: unreadable slide skipped", repr(err)[:60], flush=True)
            continue
        g = hq.groups(x, head)
        i = pos[pid]
        print(f"spot {cohort} {e}: |used-tile mean - E_used| max {np.abs(x[g < 4].mean(0) - used[i]).max():.2e}, "
              f"|all-tile mean - E| max {np.abs(x.mean(0) - d['E'][i]).max():.2e}, tiles {len(x)} vs counts {int(d['bt'][i].sum())} used", flush=True)
        done += 1
        if done == k:
            break


def synthetic():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(6, 4, 3))
    d = dict(mu=mu, bt=np.tile([40.0, 30, 20, 10], (6, 1)))
    used, std, _, _ = pooled(d, np.ones(6, bool))
    assert np.abs(used - std).max() < 1e-12, "E_std must equal E_used when every patient has the standard composition"
    print("synthetic check passed: E_std == E_used under equal composition", flush=True)


def check(_):
    pd.set_option("display.width", 250, "display.max_columns", 40)
    synthetic()
    rows = []
    for c in ("tcga", "sr386", "cptac"):
        names, data = data_of(c)
        for e in ENCS:
            d = data[e]
            nan_rows = ~np.isfinite(d["mu"]).all(-1)
            mism = int((nan_rows != (d["bt"] < cf.MIN_TILES)).sum())
            print(f"{c} {e}: group means missing {nan_rows.mean(0).round(3).tolist()}, mismatches with tile counts {mism}", flush=True)
            assert mism == 0 or c == "cptac", f"{c} {e}: missing group means do not match tile counts"
            assert np.allclose(d["shares"].sum(1), 1), (c, e)
            assert np.isfinite(d["E"]).all(), (c, e)
        print(f"{c}: patients {len(names)}, arrays consistent for {len(ENCS)} FMs", flush=True)
        if c != "cptac":
            spot_check(c, data, names)
        rows += diagnostics(c, names, data)
    print("\nLabel-free diagnostics (all patients, no labels)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    for s in SETTINGS:
        plan = [d for d in mb.load_plan(s) if d["idx"] is not None and d["n"] in NS]
        print(s, "draws at n = 50, 100:", len(plan), "repeats", sorted({d["rep"] for d in plan}), flush=True)
    print("composition check passed", flush=True)


# ---------- readout ----------

def fit_setting(setting, data_of_c, shuffle=False, kern=None):
    kern = kern or kernels
    rng = np.random.default_rng(SEED + 1)
    plan = [d for d in mb.load_plan(setting) if d["idx"] is not None and d["n"] in NS and (not shuffle or d["rep"] == 0)]
    scores = {}
    if "_to_" in setting:
        x = setting.split("_to_")[1]
        Yt = mb.setup("tcga")[1]
        n_t = len(Yt)
        sites_t = mb.sites_of("tcga", data_of_c["tcga"][0])
        n_x = len(data_of_c[x][0])
        train = np.r_[np.ones(n_t, bool), np.zeros(n_x, bool)]
        K = {f"{e}|{a}": M for e in ENCS for a, M in kern(join(data_of_c["tcga"][1][e], data_of_c[x][1][e]), train).items()}
        for d in plan:
            y = Yt[d["task"]].values[d["idx"]].astype(int)
            if shuffle:
                y = within_site(y, sites_t[d["idx"]], rng)
            for a, M in K.items():
                scores[(a, 0, d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"] + n_t, y * 2 - 1)[1]
    else:
        _, Y, folds = mb.setup(setting)
        names, data = data_of_c[setting]
        sites = mb.sites_of(setting, names)
        cur = None
        for d in plan:
            if cur != d["fold"]:
                train = folds != d["fold"]
                K = {f"{e}|{a}": M for e in ENCS for a, M in kern(data[e], train).items()}
                cur = d["fold"]
            y = Y[d["task"]].values[d["idx"]].astype(int)
            if shuffle:
                y = within_site(y, sites[d["idx"]], rng)
            for a, M in K.items():
                scores[(a, d["fold"], d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"], y * 2 - 1)[1]
    return scores


def within_site(y, s, rng):
    y = y.copy()
    for u in np.unique(s):
        i = np.where(s == u)[0]
        y[i] = rng.permutation(y[i])
    return y


def readout(_):
    data_of_c = {c: data_of(c) for c in ("tcga", "sr386")}
    for s in SETTINGS:
        sc = fit_setting(s, data_of_c)
        with open(os.path.join(OUT, f"composition_{s}.pkl"), "wb") as f:
            pickle.dump(sc, f)
        print(s, "scores saved", len(sc), flush=True)
        # recomputed E_uni / E_comp against the stored benchmark scores
        old = r1.all_scores(s)
        for a in ("E_uni", "E_comp"):
            gaps = [np.abs(np.asarray(v, float) - np.asarray(old[k], float)).max() for k, v in sc.items() if k[0].endswith("|" + a) and k in old]
            print(f"  {a}: recomputed vs stored scores, keys {len(gaps)}, max abs gap {max(gaps) if gaps else float('nan'):.2e}", flush=True)
        sh = fit_setting(s, data_of_c, shuffle=True)
        te_of, Y, _ = r1.context(s)
        auc = {}
        for (a, f, t, n, rep), v in sh.items():
            te = te_of[(f, t)]
            auc.setdefault(a.split("|")[1], []).append(roc_auc_score(Y[t].values[te], v))
        print("  shuffled-label sanity (repeat 0, mean plain AUC per arm):", {k: round(float(np.mean(v)), 3) for k, v in auc.items()}, flush=True)


# ---------- report ----------

def pairs_mean(table):
    return {f"mean5:{lab}": [(f"{e}|{a}", f"{e}|{b}") for e in ENCS] for lab, (a, b) in table.items()}


def pairs_fm(table):
    return {f"{e}:{lab}": (f"{e}|{a}", f"{e}|{b}") for e in ENCS for lab, (a, b) in table.items()}


def report(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 2000)
    arms = [f"{e}|{a}" for e in ENCS for a in ARMS]
    cr = {}
    for s in SETTINGS:
        with open(os.path.join(OUT, f"composition_{s}.pkl"), "rb") as f:
            sc = pickle.load(f)
        cr[s] = r1.crossed(s, sc, arms, NS)
    est = {s: cr[s].estimate() for s in SETTINGS}
    reps = {s: cr[s].replicates(B, SEED + j) for j, s in enumerate(SETTINGS)}

    def family(pairs, settings, title, note):
        pt, bt = {}, [dict() for _ in range(B)]
        for s in settings:
            pt.update({(c, s, n): v for (c, n), v in r1.contrast(est[s], pairs, NS).items()})
            for b in range(B):
                bt[b].update({(c, s, n): v for (c, n), v in r1.contrast(reps[s][b], pairs, NS).items()})
        return r1.boot_table(pt, bt, title, note), pt

    iv, pt = family(pairs_mean(CHAIN), SETTINGS, "PRIMARY: 5-FM means of D1..D4", "4 contrasts x 3 settings x 2 n")
    for s in SETTINGS:
        family(pairs_fm(CHAIN), (s,), f"SECONDARY per FM, {s}", "D1..D4 x 5 FMs x 2 n")
    family({**pairs_mean(SECOND), **pairs_fm(SECOND)}, SETTINGS, "SECONDARY: E_resid - E_uni, E_comp+frac - E_comp, total E_comp - E_uni", "per FM and 5-FM mean")
    # chain identity and shares of the total
    rows = []
    for s in SETTINGS:
        tot = r1.contrast(est[s], pairs_mean({"t": ("E_comp", "E_uni")}), NS)
        for n in NS:
            D = [pt[(f"mean5:{k}", s, n)] for k in ("D1_used-uni", "D2_std-used", "D3_comp-std")]
            T = tot[("mean5:t", n)]
            assert abs(sum(D) - T) < 1e-9, (s, n, sum(D), T)
            r = dict(setting=s, n=n, total=round(T, 4), D1=round(D[0], 4), D2=round(D[1], 4), D3=round(D[2], 4))
            if T >= .01:
                r.update(share_D1=round(D[0] / T, 2), share_D2=round(D[1] / T, 2), share_D3=round(D[2] / T, 2))
            rows.append(r)
    print("\nChain identity holds (D1 + D2 + D3 = E_comp - E_uni). 5-FM means and shares of the total (shares only where total >= .01)\n"
          + pd.DataFrame(rows).to_string(index=False), flush=True)
    # single-arm task-averaged AUCs with unadjusted 95% intervals
    rows = []
    for s in SETTINGS:
        for a in ARMS:
            for n in NS:
                pts = {(a, n): float(np.mean([est[s][(f"{e}|{a}", n)] for e in ENCS]))}
                bts = [{(a, n): float(np.mean([reps[s][b][(f"{e}|{a}", n)] for e in ENCS]))} for b in range(B)]
                lo, hi = r1.unadj(pts, bts)[(a, n)]
                rows.append(dict(setting=s, arm=a, n=n, AUC_5FM=round(pts[(a, n)], 4), ci95=(round(lo, 4), round(hi, 4))))
    print("\nTask-averaged AUC, 5-FM mean, unadjusted 95% crossed-bootstrap interval\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    # MCSE
    m = {}
    for s in SETTINGS:
        m.update({(lab, s, n): v for (lab, n), v in r1.mcse(cr[s], pairs_mean(CHAIN), NS).items()})
    print("\nMonte Carlo SE (10 repeats)\n" + pd.Series(m).unstack([1, 2]).round(4).to_string(), flush=True)
    # CVS vs D2 per cohort x FM (descriptive Spearman)
    rows = []
    for c in ("tcga", "sr386"):
        names, data = data_of(c)
        for e in ENCS:
            used, std, _, _ = pooled(data[e], np.ones(len(names), bool))
            cvs = ((used - std - (used - std).mean(0)) ** 2).sum() / ((used - used.mean(0)) ** 2).sum()
            d2 = est[c][(f"{e}|E_std", 100)] - est[c][(f"{e}|E_used", 100)]
            rows.append(dict(cohort=c, fm=e, CVS=round(float(cvs), 3), D2_n100=round(float(d2), 4)))
    t = pd.DataFrame(rows)
    print("\nCVS against D2 at n = 100 (descriptive; 10 correlated cells, no test)\n" + t.to_string(index=False)
          + f"\nSpearman rho = {t.CVS.rank().corr(t.D2_n100.rank()):.3f}", flush=True)


# ---------- amendment 1: share block at equal total variance ----------

ARMS2 = ("E_uni", "E_comp", "E_uni+fracEq", "E_comp+fracEq")
AMEND = {"D4eq_comp-(uni+fracEq)": ("E_comp", "E_uni+fracEq"), "F_uni_(uni+fracEq)-uni": ("E_uni+fracEq", "E_uni"), "F_comp_(comp+fracEq)-comp": ("E_comp+fracEq", "E_comp")}


def kernels2(d, train):
    Zu = cv.scale_block(d["E"], train)
    Zf = cv.scale_block(d["shares"], train) * np.sqrt(d["E"].shape[1] / d["shares"].shape[1])
    Kcomp = sum(z @ z.T for z in (ce.block(d["mu"][:, j], train) for j in range(4)))
    Ku, Kf = Zu @ Zu.T, Zf @ Zf.T
    tu, tf = np.trace(Ku[np.ix_(train, train)]), np.trace(Kf[np.ix_(train, train)])
    if not getattr(kernels2, "said", False):
        print(f"share block / embedding block total variance on the training fold: {tf / tu:.3f}", flush=True)
        kernels2.said = True
    return {"E_uni": Ku, "E_comp": Kcomp, "E_uni+fracEq": Ku + Kf, "E_comp+fracEq": Kcomp + Kf}


def readout2(_):
    data_of_c = {c: data_of(c) for c in ("tcga", "sr386")}
    for s in SETTINGS:
        sc = fit_setting(s, data_of_c, kern=kernels2)
        with open(os.path.join(OUT, f"composition2_{s}.pkl"), "wb") as f:
            pickle.dump(sc, f)
        print(s, "amendment scores saved", len(sc), flush=True)


def report2(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 500)
    arms = [f"{e}|{a}" for e in ENCS for a in ARMS2]
    est, reps = {}, {}
    for j, s in enumerate(SETTINGS):
        with open(os.path.join(OUT, f"composition2_{s}.pkl"), "rb") as f:
            sc = pickle.load(f)
        cr = r1.crossed(s, sc, arms, NS)
        est[s], reps[s] = cr.estimate(), cr.replicates(B, SEED + 50 + j)
    pairs = pairs_mean(AMEND)
    pt, bt = {}, [dict() for _ in range(B)]
    for s in SETTINGS:
        pt.update({(c, s, n): v for (c, n), v in r1.contrast(est[s], pairs, NS).items()})
        for b in range(B):
            bt[b].update({(c, s, n): v for (c, n), v in r1.contrast(reps[s][b], pairs, NS).items()})
    r1.boot_table(pt, bt, "AMENDMENT 1 (post hoc): share block at equal total variance, 5-FM means", "3 contrasts x 3 settings x 2 n")
    rows = [dict(setting=s, arm=a, n=n, AUC_5FM=round(float(np.mean([est[s][(f"{e}|{a}", n)] for e in ENCS])), 4)) for s in SETTINGS for a in ARMS2 for n in NS]
    print("\nTask-averaged AUC, 5-FM mean\n" + pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    a = ap.parse_args()
    dict(check=check, readout=readout, report=report, readout2=readout2, report2=report2)[a.mode](a)


if __name__ == "__main__":
    main()
