#!/usr/bin/env python
"""E_if against the whole-slide mean on cohorts outside TCGA. Protocol: EXTERNAL_PROTOCOL.md, fixed before any external result.

A is SR386 within cohort, the primary analysis. B trains on TCGA Aperio and tests outside. C is CPTAC within cohort. Outputs hold task-level summaries only.
"""
import os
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
import idea_pilot as ip

ROOT, SEED, OUT, MM = ip.ROOT, ip.SEED, cv.OUT, ip.MM
REPS, ALPHAS = cv.REPS, ip.ALPHAS
FIXED = list(sel.LIB) + ["E_null"]
FAMILY = {"MSI_or_dMMR": "MSI", "BRAF_V600E": "MSI", "KRAS_hotspot": "RAS", "NRAS_hotspot": "RAS", "TP53_any": "drivers", "APC_any": "drivers", "PIK3CA_any": "drivers", "SMAD4_any": "drivers", "FBXW7_any": "drivers", "TCF7L2_any": "drivers", "ARID1A_any": "drivers", "SOX9_any": "drivers", "AMER1_any": "drivers", "mucinous": "morphology", "poorly_diff": "morphology", "lvi": "invasion", "venous_invasion": "invasion", "perineural_invasion": "invasion", "node_positive": "stage", "t34": "stage", "stage34": "stage", "right_sided": "location", "rectum": "location", "died_5y": "survival"}
PAIRS = (("E_if", "E_uni"), ("E_comp", "E_uni"), ("E_comp", "E_null"), ("E_tum", "E_uni"), ("S_ev", "E_if"), ("S_bma", "E_if"), ("S_mk", "E_if"))
# EXT_RAW=1 reruns analysis A on the SR386 means that keep black tiles, the sensitivity analysis.
RAW = "_raw" if os.environ.get("EXT_RAW") else ""


def load_external(cohort, single=False):
    z = np.load(os.path.join(ROOT, f"data/features/uni2h/external_{cohort}{RAW}.npz"), allow_pickle=True)
    names = [str(n) for n in z["names"]]
    site = [n[7:9] for n in names] if cohort == "cptac" else ["SR386"] * len(names)
    meta = pd.DataFrame(dict(site=site), index=pd.Index(names, name="patient_id"))
    pre = "single_" if single else ""
    C = {k: z[pre + k].astype(np.float32) for k in ("comp", "null", "iface")}
    return meta, z[pre + "all"].astype(np.float64), C


def static_tasks(index):
    """The definitions of ip.build_tasks for tasks measured outside TCGA. No RNA, TMB or subtype."""
    m = pd.read_csv(os.path.join(MM, "mutation_matrix.tsv"), sep="\t").set_index("patient_id").reindex(index)
    c = pd.read_csv(os.path.join(MM, "clinical.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("patient_id").reindex(index).fillna("")
    rep = pd.read_csv(os.path.join(MM, "report_fields.tsv"), sep="\t", dtype=str, keep_default_na=False).drop_duplicates("patient_id").set_index("patient_id").reindex(index).fillna("")
    t = pd.read_csv(os.path.join(ROOT, "manifests/targets_long.csv"), dtype=str, keep_default_na=False)
    num = lambda s: pd.to_numeric(s.replace("", np.nan), errors="coerce")
    y = {}
    for task in ("MSI_or_dMMR", "BRAF_V600E", "KRAS_hotspot", "NRAS_hotspot"):
        y[task] = pd.to_numeric(t[t.task == task].set_index("patient_id").value, errors="coerce").reindex(index)
    for col in FAMILY:
        if col.endswith("_any") and col in m:
            y[col] = pd.to_numeric(m[col], errors="coerce")
    for col in ("mucinous", "lvi", "venous_invasion", "perineural_invasion", "died_5y"):
        y[col] = num(c[col])
    # TCGA has no structured grade, so its label is a report mention; the name stays the task key for comparison.
    tcga = index.str.startswith("TCGA")
    report = (rep.grade_mention == "poor").astype(float).where(rep.grade_mention != "")
    y["poorly_diff"] = report.where(tcga, num(c.poorly_diff))
    y["node_positive"] = (num(c.pN) > 0).astype(float).where(num(c.pN).notna())
    y["t34"] = (num(c.pT) >= 3).astype(float).where(num(c.pT).notna())
    y["stage34"] = (num(c.stage_group) >= 3).astype(float).where(num(c.stage_group).notna())
    y["right_sided"] = (c.location == "right").astype(float).where(c.location != "")
    y["rectum"] = (c.location == "rectum").astype(float).where(c.location != "")
    y = pd.DataFrame(y)
    keep = [k for k in y.columns if min((y[k] == 1).sum(), (y[k] == 0).sum()) >= 15]
    print(pd.DataFrame(dict(pos=(y[keep] == 1).sum(), neg=(y[keep] == 0).sum(), family=[FAMILY[k] for k in keep]), index=keep).to_string(), flush=True)
    return y[keep]


def score(lab, s, sites):
    return dict(auc=roc_auc_score(lab, s), within=roc_auc_score(lab, cs.centred(s, sites)))


def null_kernel(C, train):
    Z = ce.blocks(C["null"], train)
    return Z @ Z.T


def within_cohort(Y, folds, sites, E, C, sizes, floor, selectors, keep_scores=None):
    draws, rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
    # S_cv needs inner groups; a single centre has none, so it gets random ones.
    inner = sites if len(np.unique(sites)) > 1 else rng.integers(0, 5, len(sites)).astype(str)
    rows = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        base, lib = sel.kernels(E, C, train)
        kn = null_kernel(C, train)
        for t in Y.columns:
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < floor or (lab[te] == 0).sum() < floor:
                continue
            te_i = np.where(te)[0]
            head = dict(fold=int(f), family=FAMILY[t], task=t)
            for n in sizes:
                if len(pool) < n:
                    continue
                for rep in range(REPS):
                    idx = draws.choice(pool, n, replace=False)
                    b = dict(head, n=n, rep=rep)
                    if len(np.unique(lab[idx])) < 2:
                        rows += [dict(b, arm=a, auc=0.5, within=0.5, failed=1) for a in FIXED + (list(sel.SELECTORS) if selectors else [])]
                        continue
                    y = lab[idx] * 2 - 1
                    if selectors:
                        out = sel.select(base, lib, idx, te_i, y, inner, rng)
                        res = {a: (v[0], v[1], v[2]) for a, v in out.items()}
                    else:
                        res = {a: (sel.fit(K, idx, te_i, y)[1], None, None) for a, K in lib.items()}
                    res["E_null"] = (sel.fit(kn, idx, te_i, y)[1], None, None)
                    for a, (s, pick, g) in res.items():
                        rows.append(dict(b, arm=a, failed=0, choice=pick, **score(lab[te], s, sites[te]), **({f"g_{k}": v for k, v in g.items()} if g else {})))
                        if keep_scores is not None and a in ("E_uni", "E_if"):
                            keep_scores.setdefault((int(f), t, n, a), dict(te=te_i, lab=lab[te], s=[]))["s"].append(s)
        print("fold", f, "rows", len(rows), flush=True)
    return pd.DataFrame(rows)


def transfer(Ytr, Yte, E_t, C_t, E_x, C_x, sites_x):
    draws = np.random.default_rng(SEED)
    Z = np.r_[E_t, E_x]
    C = {k: np.concatenate([C_t[k], C_x[k]]) for k in ("comp", "null", "iface")}
    train = np.r_[np.ones(len(E_t), bool), np.zeros(len(E_x), bool)]
    _, lib = sel.kernels(Z, C, train)
    lib = dict(lib, E_null=null_kernel(C, train))
    rows = []
    for t in [c for c in Yte.columns if c in Ytr.columns and FAMILY[c] != "survival"]:
        lab_t, lab_x = Ytr[t].values, Yte[t].values
        pool = np.where(~np.isnan(lab_t))[0]
        te = ~np.isnan(lab_x)
        te_i = np.where(te)[0] + len(E_t)
        for n in (50, 100, 200):
            if len(pool) < n:
                continue
            for rep in range(REPS):
                idx = draws.choice(pool, n, replace=False)
                b = dict(fold=0, family=FAMILY[t], task=t, n=n, rep=rep)
                if len(np.unique(lab_t[idx])) < 2:
                    rows += [dict(b, arm=a, auc=0.5, within=0.5, failed=1) for a in lib]
                    continue
                y = lab_t[idx] * 2 - 1
                for a, K in lib.items():
                    rows.append(dict(b, arm=a, failed=0, **score(lab_x[te], sel.fit(K, idx, te_i, y)[1], sites_x[te])))
    return pd.DataFrame(rows)


def wauc(y, s, w):
    o = np.argsort(s)
    y, w = y[o], w[o]
    neg = w * (y == 0)
    pos = w * (y == 1)
    d = pos.sum() * neg.sum()
    return (pos * np.cumsum(neg)).sum() / d if d > 0 else np.nan


def patient_bootstrap(keep, n_patients, sizes=(50, 100, 200), B=500):
    """Resamples test patients over the whole cohort, keeps the draws, and reaggregates to the family balance."""
    boot = np.random.default_rng(SEED + 3)
    fam = lambda t: FAMILY[t]
    out = {n: [] for n in sizes}
    items = [(k, v, np.array(v["s"])) for k, v in keep.items() if FAMILY[k[1]] != "survival"]
    for _ in range(B):
        w = boot.multinomial(n_patients, np.ones(n_patients) / n_patients).astype(float)
        vals = {}
        for (f, t, n, a), v, S in items:
            if n in out:
                ww = w[v["te"]]
                vals[(n, a, fam(t), t, f)] = np.nanmean([wauc(v["lab"], s, ww) for s in S])
        r = pd.Series(vals)
        r.index.names = ["n", "arm", "family", "task", "fold"]
        wide = r.groupby(["n", "arm", "family", "task"]).mean().groupby(["n", "arm", "family"]).mean().unstack("arm")
        d = (wide["E_if"] - wide["E_uni"]).groupby("n").mean()
        for n in sizes:
            out[n].append(d.get(n, np.nan))
    return {n: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for n, v in out.items()}


def fam_diff(wide, a, b, boot):
    for n, g in wide.groupby(level="n"):
        d = (g[a] - g[b]).dropna().values
        bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
        yield n, d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(d)


def report(r, title, kind, pairs):
    boot = np.random.default_rng(SEED)
    core = r[r.family != "survival"]
    wide = ce.family_means(core, kind)
    print(f"\n===== {title}: {kind}, family-balanced\n" + wide.groupby(level="n").mean().round(4).to_string())
    print("paired differences, family bootstrap")
    for a, b in pairs:
        if a in wide and b in wide:
            for n, m, lo, hi, k in fam_diff(wide, a, b, boot):
                print(f"  {a:7s} - {b:7s} n={n:3d}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] over {k} families")
    print("\nE_if - E_uni by family\n" + (wide["E_if"] - wide["E_uni"]).unstack("n").round(3).to_string())
    print("\nby family at n=100\n" + wide.xs(100, level="n").round(3).to_string() if 100 in wide.index.get_level_values("n") else "")
    t = core.groupby(["n", "arm", "family", "task", "fold"])[kind].mean().groupby(["n", "arm", "family", "task"]).mean().unstack("arm")
    print("\ntask level: E_if - E_uni\n" + (t["E_if"] - t["E_uni"]).unstack("n").round(3).to_string())
    return wide


def primary(r, keep, n_patients):
    wide = report(r, "A SR386 within cohort", "auc", PAIRS)
    boot = np.random.default_rng(SEED)
    res = {n: (m, lo, hi) for n, m, lo, hi, _ in fam_diff(wide, "E_if", "E_uni", boot)}
    pb = patient_bootstrap(keep, n_patients)
    print("\npatient bootstrap of E_if - E_uni", {n: (round(a, 4), round(b, 4)) for n, (a, b) in pb.items()})
    a, b = res[50], res[100]
    if a[0] >= .01 and b[0] >= .01 and a[1] > 0 and b[1] > 0:
        verdict = "replicated" if pb[50][0] > 0 and pb[100][0] > 0 else "direction replicated, test sampling noise not excluded"
    elif a[0] <= -.01 and b[0] <= -.01 and a[2] < 0 and b[2] < 0:
        verdict = "reversed"
    elif a[0] < .01 and b[0] < .01:
        verdict = "not replicated"
    else:
        verdict = "cannot separate"
    print("VERDICT", verdict, flush=True)
    print("\nleave one family out, E_if - E_uni")
    for n in (50, 100):
        d = (wide["E_if"] - wide["E_uni"]).xs(n, level="n")
        for fam in d.index:
            v = d.drop(fam).values
            print(f"  n={n:3d} without {fam:11s}: {v.mean():+.4f}")
    ff = r[r.family != "survival"].groupby(["n", "arm", "family", "task", "fold"]).auc.mean().groupby(["n", "arm", "family", "fold"]).mean().unstack("arm")
    print("\nfold level: E_if - E_uni\n" + (ff["E_if"] - ff["E_uni"]).groupby(["n", "fold"]).mean().round(4).unstack("fold").to_string())
    print("\nE_oth - E_uni in the families where TCGA favoured it\n" + (wide["E_oth"] - wide["E_uni"]).unstack("n").round(3).reindex(["morphology", "location"]).to_string())
    rare = r[(r.family != "survival") & (r.task != "NRAS_hotspot")]
    w2 = ce.family_means(rare, "auc")
    print("\nwithout NRAS: E_if - E_uni", (w2["E_if"] - w2["E_uni"]).groupby("n").mean().round(4).to_dict())
    surv = r[r.family == "survival"].groupby(["n", "arm", "fold"]).auc.mean().groupby(["n", "arm"]).mean().unstack("arm")
    if len(surv):
        print("\ndied_5y, outside the family balance\n" + surv[["E_uni", "E_if"]].round(4).to_string())
    print("\nS_ev: share of draws choosing each reader, n=50 and n=100")
    c = r[(r.arm == "S_ev") & (r.failed == 0)]
    for n in (50, 100):
        print(f"n={n}\n" + c[c.n == n].groupby("family").choice.value_counts(normalize=True).unstack().reindex(columns=list(sel.LIB)).fillna(0).round(2).to_string())
    print("\nS_mk: mean block weight by family, n=100\n" + r[(r.arm == "S_mk") & (r.n == 100) & (r.failed == 0)].groupby("family")[[f"g_{k}" for k in sel.BASE]].mean().round(2).to_string())
    print("\nfailed draws by n", r[r.arm == "E_uni"].groupby("n").failed.mean().round(3).to_dict())
    shared = set(r.task)
    old = pd.read_csv(os.path.join(OUT, "compartment_selection_aperio.tsv.gz"), sep="\t")
    old["task"] = old.task.replace({"poorly_diff_report": "poorly_diff"})
    old = old[old.task.isin(shared) & old.arm.isin(["E_uni", "E_if", "E_comp"])]
    wt = ce.family_means(old, "within")
    print("\nTCGA reference on the shared tasks, within-site, tasks", sorted(old.task.unique()))
    print(wt.groupby(level="n").mean().round(4).to_string())
    boot = np.random.default_rng(SEED)
    for n, m, lo, hi, k in fam_diff(wt, "E_if", "E_uni", boot):
        print(f"  TCGA E_if - E_uni n={n:3d}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] over {k} families")


def shuffle_check(Y, folds, sites, E, C):
    """Training labels shuffled. Prints no task results, only the average that should sit near one half."""
    rng = np.random.default_rng(SEED + 2)
    out = {"E_uni": [], "E_if": []}
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        _, lib = sel.kernels(E, C, train)
        for t in Y.columns:
            lab = Y[t].values
            pool, te = np.where(train & ~np.isnan(lab))[0], test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 5 or (lab[te] == 0).sum() < 5 or len(pool) < 100:
                continue
            for _ in range(3):
                idx = rng.choice(pool, 100, replace=False)
                y = rng.permutation(lab[idx]) * 2 - 1
                if len(np.unique(y)) > 1:
                    for a in out:
                        out[a].append(roc_auc_score(lab[te], sel.fit(lib[a], idx, np.where(te)[0], y)[1]))
    print("shuffled training labels, AUC at n=100", {a: round(float(np.mean(v)), 4) for a, v in out.items()}, "draws", len(out["E_uni"]), flush=True)


def main():
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    meta, E, C = load_external("sr386")
    print("SR386 patients", len(meta), flush=True)
    Y = static_tasks(meta.index)
    strat = Y["MSI_or_dMMR"].fillna(-1).values
    folds = np.zeros(len(meta), int)
    for i, (_, te) in enumerate(StratifiedKFold(4, shuffle=True, random_state=SEED).split(strat, strat)):
        folds[te] = i
    sites = meta.site.values
    if os.environ.get("EXT_QC_ONLY"):
        shuffle_check(Y.drop(columns=[c for c in Y if FAMILY[c] == "survival"]), folds, sites, E, C)
        return
    keep = {}
    a = within_cohort(Y, folds, sites, E, C, cv.SIZES, 8, True, keep)
    a.to_csv(os.path.join(OUT, f"external_sr386_within{RAW}.tsv.gz"), sep="\t", index=False)
    primary(a, keep, len(meta))
    if RAW:
        return

    print("\n\n########## B: TCGA Aperio to outside cohorts", flush=True)
    tm, Et, _, _, _, keys = cv.load()
    Ct, _, _ = ce.load_compartments(keys)
    ap = ~tm.site.isin(["AA", "AG"]).values
    tm = tm[ap]
    Yt = static_tasks(tm.index)
    Ct = {k: Ct[k][ap] for k in ("comp", "null", "iface")}
    Et = Et[ap]
    b = transfer(Yt, Y, Et, Ct, E, C, sites)
    b.to_csv(os.path.join(OUT, "external_tcga_to_sr386.tsv.gz"), sep="\t", index=False)
    report(b, "B TCGA to SR386", "auc", PAIRS[:4])

    mc, Ec, Cc = load_external("cptac")
    print("\nCPTAC patients", len(mc), flush=True)
    Yc = static_tasks(mc.index)
    s = mc.site.values
    bc = transfer(Yt, Yc, Et, Ct, Ec, Cc, s)
    bc.to_csv(os.path.join(OUT, "external_tcga_to_cptac.tsv.gz"), sep="\t", index=False)
    report(bc, "B TCGA to CPTAC", "within", PAIRS[:4])
    ms, Es, Cs = load_external("cptac", single=True)
    report(transfer(Yt, Yc, Et, Ct, Es, Cs, s), "B TCGA to CPTAC, slide with the most tumour tiles", "within", PAIRS[:1])

    print("\n\n########## C: CPTAC within cohort", flush=True)
    fc = ip.make_folds(mc, 4, ())
    print("sites", mc.site.nunique(), "fold sizes", np.bincount(fc).tolist())
    c = within_cohort(Yc, fc, s, Ec, Cc, (20, 50), 5, False)
    c.to_csv(os.path.join(OUT, "external_cptac_within.tsv.gz"), sep="\t", index=False)
    wide = ce.family_means(c[c.family != "survival"], "within")
    print(wide.groupby(level="n").mean().round(4).to_string())
    boot = np.random.default_rng(SEED)
    for x, y in PAIRS[:4]:
        for n, m, lo, hi, k in fam_diff(wide, x, y, boot):
            print(f"  {x:7s} - {y:7s} n={n:3d}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] over {k} families")


if __name__ == "__main__":
    main()
