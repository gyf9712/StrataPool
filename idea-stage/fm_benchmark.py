#!/usr/bin/env python
"""E_if3 against the whole-slide mean across foundation models, on core tasks and overall survival. Protocol: FM_BENCHMARK_PROTOCOL.md, fixed before any new FM feature.

blocks ENC COHORT stores patient-level block means. qc ENC prints task counts and shuffled-label checks. dry runs the verdict self test and the whole path on UNI2-h, which is not blind.
run does every FM. Outputs hold task-level summaries only.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import cell_site_check as cs
import cell_vs_embedding as cv
import compartment_features as cf
import compartment_selection as sel
import compartment_vs_embedding as ce
import external_compartments as ec
import external_extract as ee
import external_validation as ev
import fm_extract as fx
import idea_pilot as ip
import partition_pilot as pp
import tile_selection as ts

ROOT, SEED, OUT, MM = ip.ROOT, ip.SEED, cv.OUT, ip.MM
FM_DIR = os.path.join(ROOT, "data/features/fm")
NEW = ("conch_v1", "conch_v15", "virchow2", "gigapath")
ANCHOR = "uni_v2"
ENS = "conch_v1+virchow2"
CORE = ("MSI_or_dMMR", "BRAF_V600E", "KRAS_hotspot", "PIK3CA_any", "right_sided", "node_positive", "m_status")
ARMS = ("E_uni", "E_null", "E_comp", "E_if", "E_if3")
ENS_ARMS = ("E_uni", "E_if3")
PRIMARY = (("E_if3", "E_uni"),)
SECONDARY = (("E_if3", "E_null"), ("E_comp", "E_null"), ("E_if3", "E_comp"))
SIZES = (50, 100, 200)
BOOT = (50, 100)
THIRTY = cv.REPS
MAX_MONTHS = 60.0
MIN_EVENTS = 5


def path(enc, cohort):
    return os.path.join(FM_DIR, f"{enc}_{cohort}.npz")


def head_of(enc):
    p = os.path.join(ROOT, "results/tissue/head.npz") if enc == ANCHOR else os.path.join(fx.HEADS, f"{enc}.npz")
    return dict(np.load(p, allow_pickle=True))


def blocks(enc, cohort):
    head = head_of(enc)
    classes = [str(c) for c in head["classes"]]
    rng = np.random.default_rng(cf.SEED)
    ec.FEAT = os.path.join(ee.OWN, "features", fx.GRID, enc)
    t = fx.slides(cohort)
    parts, bad = {}, []
    for r in t.itertuples():
        try:
            x, xy, _ = ec.read(r.slide_key)
        except (OSError, KeyError, AssertionError) as e:
            bad.append((r.slide_key[:30], repr(e)[:60]))
            continue
        pid = {"tcga": lambda: f"TCGA::{r.slide_key[:12]}", "cptac": lambda: f"CPTAC::{r.slide_key.split('__')[0]}", "sr386": lambda: "SURGEN::SR386::" + r.slide_key.split("_T")[1][:3]}[cohort]()
        parts.setdefault(pid, []).append(cf.slide(x, xy, head, classes, rng))
    print(f"{enc} {cohort}: slides listed {len(t)}, unreadable {len(bad)}", bad[:5], flush=True)
    shares = pd.DataFrame([p["counts"] / p["counts"].sum() for ps in parts.values() for p in ps], columns=classes)
    print("head class share medians", shares.median().round(3).to_dict())
    names, out = [], []
    for pid in sorted(parts):
        ps = parts[pid]
        keep = [p for p in ps if p["block_tiles"][0] >= cf.MIN_TILES] if cohort == "cptac" else ps
        if keep:
            names.append(pid)
            out.append(ec.pool(keep))
    block, iface = np.array([o["block_tiles"] for o in out]), np.array([o["iface_tiles"] for o in out])
    print("patients", len(names), "missing share, blocks", dict(zip(cf.BLOCKS, (block < cf.MIN_TILES).mean(0).round(3).tolist())), "interface", (iface < cf.MIN_TILES).mean(0).round(3).tolist(), flush=True)
    os.makedirs(FM_DIR, exist_ok=True)
    np.savez(path(enc, cohort), names=np.array(names), counts=np.array([o["counts"] for o in out]), block_tiles=block, iface_tiles=iface, **{k: np.array([o[k] for o in out], np.float32) for k in ec.KEYS})


def load(enc, cohort):
    z = np.load(path(enc, cohort), allow_pickle=True)
    names = [str(n) for n in z["names"]]
    site = {"tcga": lambda n: n[11:13], "cptac": lambda n: n[7:9], "sr386": lambda n: "SR386"}[cohort]
    meta = pd.DataFrame(dict(site=[site(n) for n in names]), index=pd.Index(names, name="patient_id"))
    return meta, z["all"].astype(np.float64), {k: z[k].astype(np.float32) for k in ("comp", "null", "iface")}


def tasks(index):
    ev.FAMILY.setdefault("m_status", "stage")
    y = ev.static_tasks(index)
    c = pd.read_csv(os.path.join(MM, "clinical.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("patient_id").reindex(index).fillna("")
    m = pd.to_numeric(c.pM.replace("", np.nan), errors="coerce")
    if min((m == 1).sum(), (m == 0).sum()) >= 15:
        y["m_status"] = m
    keep = [t for t in CORE if t in y]
    print("core tasks", {t: (int((y[t] == 1).sum()), int((y[t] == 0).sum())) for t in keep}, flush=True)
    return y[keep]


def survival(index, cohort):
    """Months and event, stopped at five years. NaN where the record does not allow it."""
    if cohort == "sr386":
        d = pd.read_csv(os.path.join(ROOT, "data/labels/surgen/SR386_labels.csv"), dtype=str, keep_default_na=False)
        d = d.drop_duplicates("case_id").set_index("case_id")
        days = pd.to_numeric(d.days_till_death, errors="coerce")
        months = days / 30.4375
        event = months.notna().astype(float)
        # Patients with no death date are taken as alive at five years; the file has no separate follow-up date.
        known = months.notna() | (d.died_within_5_years == "0")
        months = months.where(months.notna(), MAX_MONTHS).where(known)
        event = event.where(known)
        ids = [i.split("::")[-1] for i in index]
        t, e = months.reindex(ids).values, event.reindex(ids).values
    else:
        c = pd.read_csv(os.path.join(MM, "clinical.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("patient_id").reindex(index).fillna("")
        t = pd.to_numeric(c.os_months.replace("", np.nan), errors="coerce").values
        e = pd.to_numeric(c.os_event.replace("", np.nan), errors="coerce").values
    t, e = t.astype(float), e.astype(float)
    late = t > MAX_MONTHS
    e = np.where(late, 0.0, e)
    t = np.where(late, MAX_MONTHS, t)
    bad = ~(np.isfinite(t) & np.isfinite(e) & (t > 0))
    t[bad], e[bad] = np.nan, np.nan
    print(cohort, "survival: usable", int((~bad).sum()), "events within five years", int(np.nansum(e)), "median months", round(float(np.nanmedian(t)), 1), flush=True)
    return t, e


def martingale(t, e):
    """Null-model martingale residuals, Nelson-Aalen. The target of the one-step Cox approximation."""
    u = np.unique(t)
    at_risk = np.array([(t >= v).sum() for v in u])
    deaths = np.array([e[t == v].sum() for v in u])
    H = np.cumsum(deaths / at_risk)
    return e - H[np.searchsorted(u, t)]


def harrell(t, e, s, w=None):
    w = np.ones(len(t)) if w is None else w
    earlier = (t[:, None] < t[None, :]) & (e[:, None] == 1)
    pair = w[:, None] * w[None, :] * earlier
    d = pair.sum()
    if d <= 0:
        return np.nan
    gap = s[:, None] - s[None, :]
    return float((pair * ((gap > 0) + .5 * (gap == 0))).sum() / d)


def uno(t, e, s):
    """Harrell's pairs reweighted by the inverse squared censoring survival, estimated in the test set."""
    u = np.unique(t)
    at_risk = np.array([(t >= v).sum() for v in u])
    cens = np.array([((t == v) & (e == 0)).sum() for v in u])
    G = np.cumprod(1 - cens / at_risk)
    g = np.r_[1.0, G[:-1]][np.searchsorted(u, t)]
    g = np.maximum(g, 1e-3)
    pair = ((t[:, None] < t[None, :]) & (e[:, None] == 1)) / (g[:, None] ** 2)
    d = pair.sum()
    if d <= 0:
        return np.nan
    gap = s[:, None] - s[None, :]
    return float((pair * ((gap > 0) + .5 * (gap == 0))).sum() / d)


def kernels(E, C, train, arms=None):
    base, lib = sel.kernels(E, C, train)
    out = {a: lib[a] for a in ("E_uni", "E_comp", "E_if") if a in lib}
    out["E_if3"] = sum(base[b] for b in pp.IF3)
    out["E_null"] = ev.null_kernel(C, train)
    return {a: out[a] for a in (arms or ARMS)}


def arm_kernels(data, train, ens):
    """data is one (E, C) or, for the ensemble, two whose kernels add, the same as stacking their scaled blocks."""
    if not ens:
        return kernels(*data[0], train)
    parts = [kernels(E, C, train, ENS_ARMS) for E, C in data]
    return {a: sum(p[a] for p in parts) for a in ENS_ARMS}


def within(Y, folds, sites, data, ens, shuffle=None):
    """Same draws as partition_pilot.run, for each FM alike. Every task is its own family here, so means are task-balanced."""
    pp.fold_kernels = lambda E, C, z, f, fo, fr: arm_kernels(data, fo != f, ens)
    keep = {}
    r = pp.run(Y, lambda f: list(Y.columns), lambda t: t, folds, sites, data[0][0], data[0][1], None, False, SIZES, 8, shuffle=shuffle, keep=keep, keep_arms=("E_uni", "E_if3", "E_null"))
    return r, keep


def within_os(t, e, folds, sites, data, ens, shuffle=None):
    draws = np.random.default_rng(SEED + 5)
    rows, keep = [], {}
    ok = np.isfinite(t)
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        K = arm_kernels(data, train, ens)
        pool = np.where(train & ok)[0]
        te_i = np.where(test & ok)[0]
        for n in SIZES:
            if len(pool) < n:
                continue
            for rep in range(THIRTY):
                idx = draws.choice(pool, n, replace=False)
                tt, ee_ = t[idx], e[idx]
                if shuffle is not None:
                    p = shuffle.permutation(n)
                    tt, ee_ = tt[p], ee_[p]
                b = dict(fold=int(f), task="OS", n=n, rep=rep, events=int(ee_.sum()))
                if ee_.sum() < MIN_EVENTS:
                    rows += [dict(b, arm=a, failed=1, harrell=np.nan, uno=np.nan) for a in K]
                    continue
                y = martingale(tt, ee_)
                for a, M in K.items():
                    s = cs.centred(sel.fit(M, idx, te_i, y)[1], sites[te_i])
                    rows.append(dict(b, arm=a, failed=0, harrell=harrell(t[te_i], e[te_i], s), uno=uno(t[te_i], e[te_i], s)))
                    if a in ("E_uni", "E_if3") and n in BOOT:
                        keep.setdefault((int(f), n, a), dict(te=te_i, s=[]))["s"].append(s)
    return pd.DataFrame(rows), keep


def os_bootstrap(keep, t, e, B=300):
    """Test patients resampled over the cohort; C per fold on weighted pairs, averaged over the fold's draws."""
    boot = np.random.default_rng(SEED + 6)
    n_all = len(t)
    out = {n: [] for n in BOOT}
    for _ in range(B):
        w = boot.multinomial(n_all, np.ones(n_all) / n_all).astype(float)
        vals = {}
        for (f, n, a), v in keep.items():
            te = v["te"]
            vals[(n, a, f)] = np.nanmean([harrell(t[te], e[te], s, w[te]) for s in v["s"]])
        r = pd.Series(vals)
        r.index.names = ["n", "arm", "fold"]
        wide = r.groupby(["n", "arm"]).mean().unstack("arm")
        for n in BOOT:
            out[n].append(wide.loc[n, "E_if3"] - wide.loc[n, "E_uni"])
    return {n: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for n, v in out.items()}


def transfer(Y_t, Y_x, data_t, data_x, sites_x, ens):
    """Train on TCGA, test on the external cohort, with scaling from TCGA only."""
    draws = np.random.default_rng(SEED)
    n_t = len(data_t[0][0])
    joined = [(np.r_[Et, Ex], {k: np.concatenate([Ct[k], Cx[k]]) for k in ("comp", "null", "iface")}) for (Et, Ct), (Ex, Cx) in zip(data_t, data_x)]
    train = np.r_[np.ones(n_t, bool), np.zeros(len(sites_x), bool)]
    K = arm_kernels(joined, train, ens)
    sites = np.r_[np.array(["TCGA"] * n_t, dtype=object), sites_x]
    rows, keep = [], {}
    for task in [c for c in Y_x.columns if c in Y_t.columns]:
        lab_t, lab_x = Y_t[task].values, Y_x[task].values
        pool = np.where(~np.isnan(lab_t))[0]
        te = ~np.isnan(lab_x)
        te_i = np.where(te)[0] + n_t
        for n in SIZES:
            if len(pool) < n:
                continue
            for rep in range(THIRTY):
                idx = draws.choice(pool, n, replace=False)
                b = dict(fold=0, family=task, task=task, n=n, rep=rep)
                if len(np.unique(lab_t[idx])) < 2:
                    rows += [dict(b, arm=a, auc=.5, within=.5, failed=1) for a in K]
                    continue
                for a, M in K.items():
                    s = sel.fit(M, idx, te_i, lab_t[idx] * 2 - 1)[1]
                    rows.append(dict(b, arm=a, failed=0, **ev.score(lab_x[te], s, sites_x[te])))
                    if a in ("E_uni", "E_if3", "E_null") and n in BOOT:
                        keep.setdefault((0, task, n, a), dict(te=te_i, lab=lab_x[te], s=[]))["s"].append(s)
    return pd.DataFrame(rows), keep, sites


def transfer_os(t_t, e_t, t_x, e_x, data_t, data_x, sites_x, ens):
    draws = np.random.default_rng(SEED + 7)
    n_t = len(data_t[0][0])
    joined = [(np.r_[Et, Ex], {k: np.concatenate([Ct[k], Cx[k]]) for k in ("comp", "null", "iface")}) for (Et, Ct), (Ex, Cx) in zip(data_t, data_x)]
    K = arm_kernels(joined, np.r_[np.ones(n_t, bool), np.zeros(len(sites_x), bool)], ens)
    pool = np.where(np.isfinite(t_t))[0]
    te = np.where(np.isfinite(t_x))[0]
    rows = []
    for n in SIZES:
        for rep in range(THIRTY):
            idx = draws.choice(pool, n, replace=False)
            if e_t[idx].sum() < MIN_EVENTS:
                continue
            y = martingale(t_t[idx], e_t[idx])
            for a, M in K.items():
                s = cs.centred(sel.fit(M, idx, te + n_t, y)[1], sites_x[te])
                rows.append(dict(n=n, rep=rep, arm=a, harrell=harrell(t_x[te], e_x[te], s), uno=uno(t_x[te], e_x[te], s), events=int(e_t[idx].sum())))
    return pd.DataFrame(rows)


def verdict(res):
    """res[(cohort, n)] = (mean difference, patient lo, patient hi)."""
    cohorts = sorted({c for c, _ in res})
    good = {c: all(res[(c, n)][0] >= .01 and res[(c, n)][1] > 0 for n in BOOT) for c in cohorts}
    if all(good.values()):
        return "pass"
    if all(res[k][0] <= -.01 and res[k][2] < 0 for k in res):
        return "harmful"
    return "depends on cohort" if any(good.values()) else "not reached"


def overall(verdicts):
    k = sum(v == "pass" for v in verdicts.values())
    return "gain does not depend on UNI2-h" if k >= 3 else "depends on the FM" if k >= 1 else "gain only on UNI2-h"


def selftest():
    def fake(a, b):
        return {("tcga", n): a for n in BOOT} | {("sr386", n): b for n in BOOT}
    good, weak, bad = (.02, .01, .03), (.005, -.01, .02), (-.02, -.03, -.01)
    for a, b, want in ((good, good, "pass"), (good, weak, "depends on cohort"), (weak, good, "depends on cohort"), (bad, bad, "harmful"), (weak, weak, "not reached"), ((.02, -.01, .05), good, "depends on cohort")):
        got = verdict(fake(a, b))
        assert got == want, (a, b, got, want)
    for vs, want in ((["pass"] * 3 + ["not reached"], "gain does not depend on UNI2-h"), (["pass", "not reached"], "depends on the FM"), (["not reached"], "gain only on UNI2-h")):
        got = overall(dict(enumerate(vs)))
        assert got == want, (vs, got)
    t, e = np.array([1., 2., 3., 4.]), np.array([1., 1., 0., 1.])
    assert harrell(t, e, -t) == 1.0 and harrell(t, e, t) == 0.0 and np.isclose(martingale(t, e).sum(), 0)
    print("self test passed", flush=True)


def ridge_cox(X, t, e, lam, steps=25):
    """Newton on the Breslow partial likelihood with an L2 penalty. Only a check on the one-step readout."""
    b = np.zeros(X.shape[1])
    order = np.argsort(-t)
    X_, e_ = X[order], e[order]
    for _ in range(steps):
        r = np.exp(np.clip(X_ @ b, -30, 30))
        s0 = np.cumsum(r)
        s1 = np.cumsum(r[:, None] * X_, 0)
        g = ((X_ - s1 / s0[:, None]) * e_[:, None]).sum(0) - lam * b
        H = lam * np.eye(X.shape[1])
        for i in np.where(e_ == 1)[0]:
            m = s1[i] / s0[i]
            A = (X_[:i + 1] * r[:i + 1, None]).T @ X_[:i + 1] / s0[i]
            H += A - np.outer(m, m)
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-6:
            break
    return b


def check_os(cohort):
    """One-step readout against ridge Cox on E_uni, n=200, ten draws, first fold. Principal components keep Newton cheap."""
    meta, folds, E, C, t, e = setup_os(ANCHOR, cohort)
    sites = meta.site.values
    train, test = folds != 0, folds == 0
    pool, te = np.where(train & np.isfinite(t))[0], np.where(test & np.isfinite(t))[0]
    Z = cv.scale_block(E, train)
    K = Z @ Z.T
    draws = np.random.default_rng(SEED + 8)
    rows = []
    for _ in range(10):
        idx = draws.choice(pool, 200, replace=False)
        s1 = cs.centred(sel.fit(K, idx, te, martingale(t[idx], e[idx]))[1], sites[te])
        mu = Z[idx].mean(0)
        U, S, Vt = np.linalg.svd(Z[idx] - mu, full_matrices=False)
        P = Vt[:30].T
        row = dict(one_step=harrell(t[te], e[te], s1))
        for lam in (1, 10, 100):
            b = ridge_cox((Z[idx] - mu) @ P, t[idx], e[idx], lam)
            row[f"cox_{lam}"] = harrell(t[te], e[te], cs.centred((Z[te] - mu) @ P @ b, sites[te]))
        rows.append(row)
    print(f"survival readout check, {cohort}, n=200, first fold, Harrell C\n" + pd.DataFrame(rows).mean().round(3).to_string(), flush=True)


def make_folds(cohort, meta, Y):
    if cohort == "tcga":
        return ip.make_folds(meta, 4, ())
    strat = Y["MSI_or_dMMR"].fillna(-1).values
    folds = np.zeros(len(meta), int)
    for i, (_, te) in enumerate(StratifiedKFold(4, shuffle=True, random_state=SEED).split(strat, strat)):
        folds[te] = i
    return folds


def setup_os(enc, cohort):
    meta, E, C = load(enc, cohort)
    Y = tasks(meta.index)
    t, e = survival(meta.index, cohort)
    return meta, make_folds(cohort, meta, Y), E, C, t, e


def task_table(r):
    """Failed draws stay at .5, as in every earlier analysis."""
    return pp.merge_seeds(r).groupby(["n", "task", "fold", "arm"]).within.mean().groupby(["n", "task", "arm"]).mean().unstack("arm")


def report(enc, cohort, r, keep, sites, fam):
    """Prints the core table for one FM and cohort. Returns the verdict input."""
    w = task_table(r)
    means = w.groupby("n").mean()
    print(f"\n===== {enc}, {cohort}: task-balanced AUC\n" + means[[a for a in ARMS if a in means]].round(4).to_string())
    pb = ts.patient_bootstrap(keep, sites, fam, [p for p in PRIMARY + SECONDARY[:1] if p[0] in means and p[1] in means])
    res = {}
    for (a, b, n), (lo, hi) in pb.items():
        m = float(means.loc[n, a] - means.loc[n, b])
        print(f"  {a} - {b} n={n}: {m:+.4f} patient bootstrap ({lo:+.4f}, {hi:+.4f})")
        if (a, b) in PRIMARY:
            res[(cohort, n)] = (m, lo, hi)
    for n in SIZES:
        if n in means.index and "E_null" in means:
            print(f"  n={n}", {f"{a}-{b}": round(float(means.loc[n, a] - means.loc[n, b]), 4) for a, b in SECONDARY})
    print("per task, E_uni and E_if3\n" + w[["E_uni", "E_if3"]].unstack("n").round(3).to_string())
    for n in BOOT:
        d = (w["E_if3"] - w["E_uni"]).xs(n, level="n")
        print(f"without the largest task, n={n}: {float(d.drop(d.idxmax()).mean()):+.4f} (largest {d.idxmax()})", flush=True)
    return res


def report_os(enc, cohort, r, keep, t, e):
    ok = r[r.failed == 0]
    m = ok.groupby(["n", "arm"])[["harrell", "uno"]].mean().unstack("arm")
    print(f"\n{enc}, {cohort}: overall survival, Harrell C\n" + m["harrell"].round(4).to_string() + "\nUno C\n" + m["uno"].round(4).to_string())
    print("events in training draws by n", ok.groupby("n").events.median().to_dict(), "; failed draws", r.groupby("n").failed.mean().round(3).to_dict())
    pb = os_bootstrap(keep, t, e)
    for n, (lo, hi) in pb.items():
        print(f"  OS E_if3 - E_uni n={n}: {float(m['harrell'].loc[n, 'E_if3'] - m['harrell'].loc[n, 'E_uni']):+.4f} patient bootstrap ({lo:+.4f}, {hi:+.4f})", flush=True)


def analyse(enc, data_of, ens):
    """Within TCGA and SR386, then transfer. data_of(cohort) returns [(E, C)] per member FM."""
    res = {}
    ys, metas = {}, {}
    for cohort in ("tcga", "sr386"):
        meta = load(ANCHOR if ens else enc, cohort)[0]
        Y = tasks(meta.index)
        folds = make_folds(cohort, meta, Y)
        ys[cohort], metas[cohort] = Y, meta
        data = data_of(cohort)
        fam = {t: t for t in Y.columns}
        r, keep = within(Y, folds, meta.site.values, data, ens)
        r.to_csv(os.path.join(OUT, f"fm_{enc}_{cohort}.tsv.gz"), sep="\t", index=False)
        res.update(report(enc, cohort, r, keep, meta.site.values, fam))
        t, e = survival(meta.index, cohort)
        ro, ko = within_os(t, e, folds, meta.site.values, data, ens)
        ro.to_csv(os.path.join(OUT, f"fm_{enc}_{cohort}_os.tsv.gz"), sep="\t", index=False)
        report_os(enc, cohort, ro, ko, t, e)
    for x in ("sr386", "cptac"):
        meta_x = load(ANCHOR if ens else enc, x)[0]
        Yx = ys.get(x) if x in ys else tasks(meta_x.index)
        sites_x = meta_x.site.values
        r, keep, sites = transfer(ys["tcga"], Yx, data_of("tcga"), data_of(x), sites_x, ens)
        r.to_csv(os.path.join(OUT, f"fm_{enc}_tcga_to_{x}.tsv.gz"), sep="\t", index=False)
        fam = {t: t for t in Yx.columns}
        report(enc, f"TCGA to {x}", r, keep, sites, fam)
        if x == "sr386":
            t_t, e_t = survival(metas["tcga"].index, "tcga")
            t_x, e_x = survival(meta_x.index, x)
            ro = transfer_os(t_t, e_t, t_x, e_x, data_of("tcga"), data_of(x), sites_x, ens)
            print(f"\n{enc}, TCGA to SR386: overall survival\n" + ro.groupby(["n", "arm"])[["harrell", "uno"]].mean().unstack("arm").round(4).to_string(), flush=True)
    return res


def data_for(enc):
    return lambda cohort: [(load(enc, cohort)[1], load(enc, cohort)[2])]


def run_enc(enc):
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    selftest()
    if enc == ENS:
        members = enc.split("+")
        res = analyse(enc, lambda cohort: [(load(m, cohort)[1], load(m, cohort)[2]) for m in members], True)
    else:
        res = analyse(enc, data_for(enc), False)
    print(f"\nVERDICT {enc}:", verdict(res), res, flush=True)


def combine(_):
    """Reads the per-FM logs and applies the across-FM rule."""
    verdicts = {}
    for enc in NEW:
        with open(os.path.join(ROOT, f"idea-stage/FM_RUN_{enc}.txt")) as f:
            m = re.findall(rf"VERDICT {enc}: ([a-zA-Z ]+?) \{{", f.read())
        verdicts[enc] = m[-1] if m else "no verdict"
    print(verdicts)
    print("ACROSS FMs:", overall(verdicts), flush=True)


def qc(enc):
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    for cohort in ("tcga", "sr386"):
        meta, E, C = load(enc, cohort)
        Y = tasks(meta.index)
        folds = make_folds(cohort, meta, Y)
        r, _ = within(Y, folds, meta.site.values, [(E, C)], False, shuffle=np.random.default_rng(SEED + 2))
        r = r[(r.failed == 0) & (r.n == 100)]
        print(f"{enc} {cohort}, shuffled labels, n=100\n" + r[r.arm.isin(["E_uni", "E_if3"])].groupby("arm")[["within", "auc"]].mean().round(4).to_string())
        t, e = survival(meta.index, cohort)
        ro, _ = within_os(t, e, folds, meta.site.values, [(E, C)], False, shuffle=np.random.default_rng(SEED + 3))
        ro = ro[(ro.failed == 0) & (ro.n == 100)]
        print(f"shuffled survival, n=100\n" + ro[ro.arm.isin(["E_uni", "E_if3"])].groupby("arm")[["harrell", "uno"]].mean().round(4).to_string(), flush=True)


def dry(_):
    """Whole path on UNI2-h, already seen on these tasks. Also own features against the public ones."""
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    selftest()
    meta, E, _ = load(ANCHOR, "tcga")
    z = np.load(os.path.join(ROOT, "data/features/uni2h/means.npz"), allow_pickle=True)
    pub = {str(n).upper(): i for i, n in enumerate(z["names"])}
    t = fx.tcga_slides()
    key = {f"TCGA::{k[:12]}": k.upper() for k in t.slide_key}
    cos = [float(a @ z["X"][pub[key[p]]] / (np.linalg.norm(a) * np.linalg.norm(z["X"][pub[key[p]]]))) for p, a in zip(meta.index, E)]
    print("own against public UNI2-h means, cosine", pd.Series(cos).describe().round(4).to_dict(), flush=True)
    for cohort in ("tcga", "sr386"):
        check_os(cohort)
    run_enc(ANCHOR)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "blocks":
        blocks(sys.argv[2], sys.argv[3])
    else:
        dict(qc=qc, dry=dry, run=run_enc, combine=combine)[mode](sys.argv[2])
