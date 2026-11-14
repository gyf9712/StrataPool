#!/usr/bin/env python
"""Three pilots on TCGA-CRC CONCH v1.5 tile features. Criteria were fixed before any result was seen.

A. Task prior. Learn w ~ N(0, rho*C + (1-rho)*I) from source tasks with the target's family held out,
   and predict a held-out site from K+K labels.
   PASS: family-balanced mean AUC gain over ridge >= 0.02 at K in {4,8,16}, above the same prior learned
   from source labels shuffled within site.
B. Evidence spectrum. Score tiles with the mean-pool direction, then pool with tau*log mean exp(a/tau)
   after Gaussian smoothing of scale l. tau=inf is the mean. Choices are made on training sites only.
   PASS: nested choice beats the mean by >= 0.03 with a fold-then-patient bootstrap interval above 0 on
   >= 20% of tasks; the chosen values differ by task; and the spatial reader beats permuted coordinates
   (paired, p < 0.05) on >= 3 tasks.
C. Task fingerprint. Whole-site AUC gains: composition + morphology over composition, composition +
   arrangement over composition. Arrangement subtracts what composition alone predicts.
   PASS: >= 5 tasks where morphology adds >= 0.05 and >= 5 tasks where composition has AUC >= 0.6 and
   morphology adds < 0.01.

RNA modules are fit per outer fold on training sites only, and evaluated only in that fold. AUC is computed
per fold and averaged, never pooled. This is one cancer, so a pass only keeps an idea alive. It does not
test generality, nor the no-validation selection idea, which has no pilot here.
"""
import os
import re
import sys
import warnings

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "idea_pilot")
MM = os.path.join(ROOT, "data", "multimodal")
RNA = os.path.join(ROOT, "data/labels/cbioportal/coadread_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt")
SEED = 20261103
KS = (4, 8, 16)
REPS = 20
TAUS = (np.inf, 2.0, 1.0, 0.5, 0.25)
SCALES = (0, 1, 2, 4)
READERS = [(np.inf, 0)] + [(t, s) for t in TAUS[1:] for s in SCALES]
SPATIAL = [(t, s) for t in TAUS[1:] for s in SCALES[1:]]
ALPHAS = np.logspace(-4, 4, 17)
TMB_HIGH = 10.0
FAMILIES = {"MSI": ["MSI_or_dMMR", "BRAF_V600E", "subtype_MSI", "tmb_high", "ACVR2A_any", "RNF43_any"], "RAS": ["KRAS_hotspot", "NRAS_hotspot", "pathway_RAS_RAF"],
            "drivers": ["TP53_any", "APC_any", "PIK3CA_any", "SMAD4_any", "FBXW7_any", "TCF7L2_any", "ARID1A_any", "SOX9_any", "AMER1_any", "subtype_CIN", "subtype_GS"],
            "morphology": ["mucinous", "poorly_diff_report"], "invasion": ["lvi", "venous_invasion", "perineural_invasion"], "stage": ["node_positive", "t34", "stage34"], "location": ["right_sided", "rectum"]}


def load_slides():
    d = pd.read_csv(os.path.join(OUT, "slides.tsv"), sep="\t")
    rows, tiles = [], {}
    for r in d.itertuples():
        p = os.path.join(OUT, "features/hest_physical/conch_v15", f"{r.slide_key}.h5")
        c = os.path.join(OUT, "coords/hest_512px/patches", f"{r.slide_key}_patches.h5")
        if not (os.path.exists(p) and os.path.exists(c)):
            continue
        try:
            with h5py.File(p, "r") as f:
                x = np.squeeze(f["features"][:]).astype(np.float32)
            with h5py.File(c, "r") as f:
                xy, lv0 = f["coords"][:], float(f["coords"].attrs["patch_size_level0"])
        except (OSError, KeyError):
            continue
        if x.ndim != 2 or len(x) != len(xy) or len(x) < 50 or not np.isfinite(x).all():
            continue
        pid = f"TCGA::{r.case}"
        tiles[pid] = (x, np.round((xy - xy.min(0)) / lv0).astype(int))
        rows.append(dict(patient_id=pid, site=r.tss, n=len(x)))
    meta = pd.DataFrame(rows).set_index("patient_id")
    assert meta.index.is_unique
    return meta, np.stack([tiles[p][0].mean(0) for p in meta.index]), tiles


def make_folds(meta, n=3, reserved=("AA", "AG")):
    """Reserved sites are their own folds; the other sites go whole into n folds by size."""
    folds = {s: i for i, s in enumerate(reserved)}
    sizes = {len(reserved) + i: 0 for i in range(n)}
    for site, k in meta[~meta.site.isin(folds)].site.value_counts().items():
        j = min(sizes, key=sizes.get)
        folds[site] = j
        sizes[j] += k
    return meta.site.map(folds).values


def meta_of(sites, mask):
    return pd.DataFrame(dict(site=sites[mask]))


def load_rna(index):
    r = pd.read_csv(RNA, sep="\t", low_memory=False).dropna(subset=["Hugo_Symbol"]).drop(columns="Entrez_Gene_Id", errors="ignore").drop_duplicates("Hugo_Symbol").set_index("Hugo_Symbol")
    keep = [c for c in r.columns if c.endswith("-01")]
    r = r[keep]
    r.columns = [f"TCGA::{c[:12]}" for c in r.columns]
    r = r.loc[:, ~r.columns.duplicated()]
    return np.log2(r[[c for c in index if c in r.columns]].astype(float).fillna(0) + 1)


def rna_modules(v, train_ids, fold, n_modules=16):
    """Modules from training sites only: genes, scaling, clusters, families and thresholds. Returns labels for everyone."""
    tr = [c for c in v.columns if c in train_ids]
    genes = v[tr].var(axis=1).nlargest(4000).index
    mu, sd = v.loc[genes, tr].mean(1), v.loc[genes, tr].std(1).replace(0, 1)
    z = v.loc[genes].sub(mu, axis=0).div(sd, axis=0)
    km = MiniBatchKMeans(n_modules, random_state=SEED + fold, n_init=5, batch_size=1024).fit(z[tr].values)
    scores = pd.DataFrame({f"rna{m:02d}@f{fold}": z.values[km.labels_ == m].mean(0) for m in range(n_modules)}, index=z.columns)
    corr = scores[scores.index.isin(tr)].corr().abs().values
    fam = list(range(n_modules))
    for i in range(n_modules):
        for j in range(i):
            if corr[i, j] > 0.5:
                old, new = fam[i], fam[j]
                fam = [new if f == old else f for f in fam]
    y = (scores > scores[scores.index.isin(tr)].median()).astype(float)
    print(f"fold {fold} RNA modules", {f"rna{m:02d}": genes[km.labels_ == m][:3].tolist() for m in range(n_modules)})
    return y, {c: f"rna_f{fold}_{fam[m]}" for m, c in enumerate(scores.columns)}


def build_tasks(meta, folds):
    index = meta.index
    m = pd.read_csv(os.path.join(MM, "mutation_matrix.tsv"), sep="\t").set_index("patient_id").reindex(index)
    c = pd.read_csv(os.path.join(MM, "clinical.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("patient_id").reindex(index).fillna("")
    mol = pd.read_csv(os.path.join(MM, "molecular.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("patient_id").reindex(index).fillna("")
    t = pd.read_csv(os.path.join(ROOT, "manifests/targets_long.csv"), dtype=str, keep_default_na=False)
    y = {}
    for task in ("MSI_or_dMMR", "BRAF_V600E", "KRAS_hotspot", "NRAS_hotspot"):
        y[task] = pd.to_numeric(t[t.task == task].set_index("patient_id").value, errors="coerce").reindex(index)
    for col in m.columns:
        if col.endswith("_any") or col.startswith("pathway_"):
            y[col] = pd.to_numeric(m[col], errors="coerce")
    num = lambda s: pd.to_numeric(s.replace("", np.nan), errors="coerce")
    tmb = num(mol.tmb_nonsyn)
    y["tmb_high"] = (tmb >= TMB_HIGH).astype(float).where(tmb.notna())
    for s in ("MSI", "CIN", "GS"):
        y[f"subtype_{s}"] = mol.subtype.str.contains(s).astype(float).where(mol.subtype != "")
    for col in ("mucinous", "lvi", "venous_invasion", "perineural_invasion"):
        y[col] = num(c[col])
    # TCGA has no structured grade. A report naming a grade is a mention, not a pathology review.
    rep = pd.read_csv(os.path.join(MM, "report_fields.tsv"), sep="\t", dtype=str, keep_default_na=False).drop_duplicates("patient_id").set_index("patient_id").reindex(index).fillna("")
    y["poorly_diff_report"] = (rep.grade_mention == "poor").astype(float).where(rep.grade_mention != "")
    y["node_positive"] = (num(c.pN) > 0).astype(float).where(num(c.pN).notna())
    y["t34"] = (num(c.pT) >= 3).astype(float).where(num(c.pT).notna())
    y["stage34"] = (num(c.stage_group) >= 3).astype(float).where(num(c.stage_group).notna())
    y["right_sided"] = (c.location == "right").astype(float).where(c.location != "")
    y["rectum"] = (c.location == "rectum").astype(float).where(c.location != "")
    y = pd.DataFrame(y)
    family = {task: fam for fam, tasks in FAMILIES.items() for task in tasks}
    keep = [k for k in y.columns if k in family and min((y[k] == 1).sum(), (y[k] == 0).sum()) >= 15]
    Y = y[keep]
    fam = {k: family[k] for k in keep}
    print("static tasks", len(keep))
    print(pd.DataFrame(dict(pos=(Y == 1).sum(), neg=(Y == 0).sum(), family=[fam[k] for k in keep]), index=keep).to_string())
    v = load_rna(index)
    only = {}
    for f in np.unique(folds):
        ry, rf = rna_modules(v, set(index[folds != f]), int(f))
        Y = Y.join(ry.reindex(index))
        fam.update(rf)
        only.update({col: int(f) for col in ry.columns})
    print("RNA patients", v.shape[1])
    return Y, fam, only


def tasks_in(Y, only, f):
    return [t for t in Y.columns if only.get(t, f) == f]


def report_family(family):
    return "RNA" if family.startswith("rna") else family


def evidence_fit(X, y, Sigma_half=None):
    """Bayesian linear model with the prior scale chosen by marginal likelihood. Returns weights and evidence."""
    Z = X if Sigma_half is None else X @ Sigma_half
    Zc = Z - Z.mean(0)
    yc = y - y.mean()
    K = Zc @ Zc.T
    scale = max(np.median(np.diag(K)), 1e-9)
    vals, vecs = np.linalg.eigh(K)
    vals = np.clip(vals, 0, None) / scale
    p = vecs.T @ yc
    n = len(y)
    best, a = -np.inf, 1.0
    for alpha in ALPHAS:
        d = 1 + alpha * vals
        ev = -0.5 * n * np.log((p ** 2 / d).sum() / n + 1e-12) - 0.5 * np.log(d).sum()
        if ev > best:
            best, a = ev, alpha
    w = Zc.T @ (vecs @ (p / (1 + a * vals))) * a / scale
    return (w if Sigma_half is None else Sigma_half @ w), best


def source_weights(X, Y, train, tasks, sites=None, rng=None):
    """{task: unit weight}. With rng, labels are shuffled within site, which keeps each site's prevalence."""
    out = {}
    for t in tasks:
        ok = train & Y[t].notna().values
        y = Y[t].values[ok].copy()
        if min((y == 1).sum(), (y == 0).sum()) < 10:
            continue
        if rng is not None:
            for s in np.unique(sites[ok]):
                i = np.where(sites[ok] == s)[0]
                y[i] = rng.permutation(y[i])
        w, _ = evidence_fit(X[ok], y * 2 - 1)
        out[t] = w / (np.linalg.norm(w) + 1e-12)
    return out


def prior_half(W, rho, d):
    """Square root of rho*C + (1-rho)*I, with C scaled to trace d."""
    U, S, _ = np.linalg.svd(W.T, full_matrices=False)
    lam = (S ** 2) / (S ** 2).sum() * d
    return (U * (np.sqrt(rho * lam + (1 - rho)) - np.sqrt(1 - rho))) @ U.T + np.sqrt(1 - rho) * np.eye(d)


def pilot_a(X, Y, fam, only, folds, sites):
    rng = np.random.default_rng(SEED)
    d = X.shape[1]
    rows = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        # Source labels and support patients come from different sites: a new cohort has no auxiliary labels.
        part = make_folds(meta_of(sites, train), 2, reserved=())
        idx = np.where(train)[0]
        source, support = np.zeros(len(X), bool), np.zeros(len(X), bool)
        source[idx[part == int(f) % 2]] = True
        support[idx[part != int(f) % 2]] = True
        mu, sd = X[train].mean(0), X[train].std(0).mean()
        Xs = (X - mu) / sd
        pca = PCA(32, random_state=SEED).fit(Xs[train]).components_.T
        rand = np.linalg.qr(rng.normal(size=(d, 32)))[0]
        cols = tasks_in(Y, only, f)
        for family in sorted({fam[t] for t in cols}):
            targets = [t for t in cols if fam[t] == family]
            sources = [t for t in cols if fam[t] != family]
            W = np.array(list(source_weights(Xs, Y, source, sources).values()))
            Wn = np.array(list(source_weights(Xs, Y, source, sources, sites, np.random.default_rng(SEED + int(f))).values()))
            if len(W) < 8 or len(Wn) < 8:
                continue
            arms = {"ridge": None, "pca32": pca, "random32": rand, "prior_rho0.5": prior_half(W, 0.5, d), "prior_rho0.9": prior_half(W, 0.9, d), "prior_rho1": prior_half(W, 0.999, d), "null_rho0.9": prior_half(Wn, 0.9, d)}
            for t in targets:
                lab = Y[t].values
                pos, neg = np.where(support & (lab == 1))[0], np.where(support & (lab == 0))[0]
                te = test & ~np.isnan(lab)
                if (lab[te] == 1).sum() < 5 or (lab[te] == 0).sum() < 5:
                    continue
                for K in KS:
                    if min(len(pos), len(neg)) < K:
                        continue
                    for rep in range(REPS):
                        idx = np.r_[rng.choice(pos, K, replace=False), rng.choice(neg, K, replace=False)]
                        y = lab[idx] * 2 - 1
                        ev_best, auc_best = -np.inf, None
                        for arm, H in arms.items():
                            w, ev = evidence_fit(Xs[idx], y, H)
                            auc = roc_auc_score(lab[te], Xs[te] @ w)
                            rows.append(dict(fold=int(f), family=report_family(family), task=t, K=K, rep=rep, arm=arm, auc=auc))
                            if arm in ("ridge", "prior_rho0.5", "prior_rho0.9", "prior_rho1") and ev > ev_best:
                                ev_best, auc_best = ev, auc
                        rows.append(dict(fold=int(f), family=report_family(family), task=t, K=K, rep=rep, arm="prior_evidence", auc=auc_best))
        print("A fold", f, "rows", len(rows), flush=True)
    r = pd.DataFrame(rows)
    if r.empty:
        print("no task had enough labels for this pilot")
        return
    r.to_csv(os.path.join(OUT, "pilot_a.tsv.gz"), sep="\t", index=False)
    # Repeats -> fold -> task -> family, so large families and easy folds do not dominate.
    task = r.groupby(["K", "arm", "family", "task", "fold"]).auc.mean().groupby(["K", "arm", "family", "task"]).mean()
    fm = task.groupby(["K", "arm", "family"]).mean().reset_index()
    tab = fm.pivot_table(index="K", columns="arm", values="auc").round(4)
    print("\nA family-balanced AUC\n" + tab.to_string())
    print("\nA gain over ridge\n" + tab.sub(tab["ridge"], axis=0).round(4).to_string())
    byfam = fm[fm.K == 8].pivot_table(index="family", columns="arm", values="auc")
    print("\nA K=8 gain over ridge by family\n" + byfam.sub(byfam["ridge"], axis=0).round(3).to_string())
    pf = r[r.K == 8].groupby(["arm", "fold"]).auc.mean().unstack(0)
    print("\nA K=8 gain over ridge by fold\n" + pf.sub(pf["ridge"], axis=0).round(3).to_string())


def spectrum(X, Y, fam, only, folds):
    """Do task directions lie in high-variance directions? Descriptive, on all patients of fold 0's task set."""
    Xs = (X - X.mean(0)) / X.std(0).mean()
    comps = PCA(min(128, len(X) - 1), random_state=SEED).fit(Xs).components_
    half = np.random.default_rng(SEED).random(len(X)) < 0.5
    cols = tasks_in(Y, only, 0)
    A, B = source_weights(Xs, Y, half, cols), source_weights(Xs, Y, ~half, cols)
    common = sorted(set(A) & set(B))
    WA, WB = np.array([A[t] for t in common]), np.array([B[t] for t in common])
    repro = (WA * WB).sum(1)
    print(f"split-half weight cosine over {len(common)} tasks: median {np.median(repro):.3f}, range {repro.min():.3f} to {repro.max():.3f}")
    C = (WA.T @ WB + WB.T @ WA) / 2 / len(common)
    pos = np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)
    print(f"task spectrum participation ratio {pos.sum() ** 2 / (pos ** 2).sum():.1f}; top eigenvalue share {pos[0] / pos.sum():.3f}")
    sv = np.linalg.svd(Xs - Xs.mean(0), compute_uv=False) ** 2
    print(f"data spectrum participation ratio {sv.sum() ** 2 / (sv ** 2).sum():.1f}")
    everyone = np.ones(len(X), bool)
    rows = []
    for family in sorted({fam[t] for t in cols}):
        tgt = list(source_weights(Xs, Y, everyone, [t for t in cols if fam[t] == family]).values())
        src = list(source_weights(Xs, Y, everyone, [t for t in cols if fam[t] != family]).values())
        if not tgt or len(src) < 8:
            continue
        tgt, Us = np.array(tgt), np.linalg.svd(np.array(src).T, full_matrices=False)[0]
        for k in (4, 8, 16, 32):
            if k <= Us.shape[1]:
                rows.append(dict(family=family, k=k, pca=((tgt @ comps[:k].T) ** 2).sum(1).mean(), task=((tgt @ Us[:, :k]) ** 2).sum(1).mean(), random=k / X.shape[1]))
    r = pd.DataFrame(rows)
    if r.empty:
        print("no task had enough labels for this pilot")
        return
    print("share of held-out-family weight energy inside the top-k subspace\n" + r.groupby("k")[["pca", "task", "random"]].mean().round(4).to_string())


def smooth(score, g, scale):
    if scale == 0:
        return score
    h, w = g[:, 1].max() + 1, g[:, 0].max() + 1
    if h * w > 4_000_000:
        return score
    im, mask = np.zeros((h, w)), np.zeros((h, w))
    im[g[:, 1], g[:, 0]] = score
    mask[g[:, 1], g[:, 0]] = 1
    return (ndimage.gaussian_filter(im, scale, truncate=3) / np.maximum(ndimage.gaussian_filter(mask, scale, truncate=3), 1e-6))[g[:, 1], g[:, 0]]


def lse(a, tau):
    if np.isinf(tau):
        return a.mean()
    z = a / tau
    m = z.max()
    return tau * (m + np.log(np.exp(z - m).mean()))


def read_bag(p, tiles, w, mu, sd, scale_a, readers, rng=None):
    x, g = tiles[p]
    a = (((x - mu) / sd) @ w) / scale_a
    if rng is not None:
        a = rng.permutation(a)
    cache = {}
    out = []
    for tau, s in readers:
        if s not in cache:
            cache[s] = smooth(a, g, s)
        out.append(lse(cache[s], tau))
    return out


def read_all(pids, tiles, w, mu, sd, scale_a, readers, seed=None):
    rng = None if seed is None else np.random.default_rng(seed)
    return np.array([read_bag(p, tiles, w, mu, sd, scale_a, readers, rng) for p in pids])


def fold_auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def b_task(task, Y, X, meta, tiles, folds, only, sites):
    lab = Y[task].values
    pids = meta.index.values
    evals = []
    chosen = []
    for f in np.unique(folds):
        if only.get(task, f) != f:
            continue
        tr, te = (folds != f) & ~np.isnan(lab), (folds == f) & ~np.isnan(lab)
        if (lab[te] == 1).sum() < 3 or (lab[te] == 0).sum() < 3 or min((lab[tr] == 1).sum(), (lab[tr] == 0).sum()) < 10:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0).mean()
        Xs = (X - mu) / sd
        # Inner folds hold out whole training sites.
        inner_meta = meta[tr]
        part = make_folds(inner_meta, 3, reserved=())
        idx = np.where(tr)[0]
        inner = np.full((3, len(READERS)), np.nan)
        for k in range(3):
            a, b = idx[part != k], idx[part == k]
            if (lab[b] == 1).sum() < 2 or (lab[b] == 0).sum() < 2 or min((lab[a] == 1).sum(), (lab[a] == 0).sum()) < 5:
                continue
            wi, _ = evidence_fit(Xs[a], lab[a] * 2 - 1)
            P = read_all(pids[b], tiles, wi, mu, sd, np.std(Xs[a] @ wi) + 1e-9, READERS)
            inner[k] = [roc_auc_score(lab[b], P[:, j]) for j in range(len(READERS))]
        score = np.nanmean(inner, 0)
        if np.isnan(score).all():
            continue
        best = int(np.nanargmax(score))
        spatial_best = max(SPATIAL, key=lambda r: score[READERS.index(r)])
        chosen.append(READERS[best])
        w, _ = evidence_fit(Xs[tr], lab[tr] * 2 - 1)
        scale_a = np.std(Xs[tr] @ w) + 1e-9
        P = read_all(pids[te], tiles, w, mu, sd, scale_a, READERS)
        S = P[:, READERS.index(spatial_best)]
        perms = [read_all(pids[te], tiles, w, mu, sd, scale_a, [spatial_best], seed=SEED + i)[:, 0] for i in range(20)]
        evals.append(dict(f=int(f), y=lab[te], mean=P[:, 0], nested=P[:, best], spatial=S, perms=perms, all=P))
    if not evals:
        return None
    mean_auc = np.mean([fold_auc(e["y"], e["mean"]) for e in evals])
    nested_auc = np.mean([fold_auc(e["y"], e["nested"]) for e in evals])
    spatial_auc = np.mean([fold_auc(e["y"], e["spatial"]) for e in evals])
    perm_auc = [np.mean([fold_auc(e["y"], e["perms"][i]) for e in evals]) for i in range(20)]
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(500):
        ds = []
        for e in rng.choice(len(evals), len(evals), replace=True):
            e = evals[e]
            i = rng.integers(0, len(e["y"]), len(e["y"]))
            if len(np.unique(e["y"][i])) == 2:
                ds.append(roc_auc_score(e["y"][i], e["nested"][i]) - roc_auc_score(e["y"][i], e["mean"][i]))
        if ds:
            diffs.append(np.mean(ds))
    res = dict(task=task, folds=len(evals), n=int(sum(len(e["y"]) for e in evals)), mean_auc=mean_auc, nested_auc=nested_auc, lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)),
               spatial_auc=spatial_auc, perm_auc=float(np.mean(perm_auc)), spatial_p=float((1 + sum(p >= spatial_auc for p in perm_auc)) / 21), chosen=str(chosen))
    for j, (tau, s) in enumerate(READERS):
        res[f"t{tau}_l{s}"] = np.mean([fold_auc(e["y"], e["all"][:, j]) for e in evals])
    return res


def pilot_b(Y, X, meta, tiles, folds, only, sites):
    out = Parallel(n_jobs=int(os.environ.get("LSB_DJOB_NUMPROC", 4)), backend="threading")(delayed(b_task)(t, Y, X, meta, tiles, folds, only, sites) for t in Y.columns)
    r = pd.DataFrame([o for o in out if o])
    if r.empty:
        print("no task had enough labels for this pilot")
        return
    r["gain"] = r.nested_auc - r.mean_auc
    r.to_csv(os.path.join(OUT, "pilot_b.tsv"), sep="\t", index=False)
    print("\nB per task\n" + r[["task", "folds", "n", "mean_auc", "nested_auc", "gain", "lo", "hi", "spatial_auc", "perm_auc", "spatial_p", "chosen"]].round(3).sort_values("gain", ascending=False).to_string())
    print(f"B tasks with gain >= 0.03 and lo > 0: {int(((r.gain >= 0.03) & (r.lo > 0)).sum())} of {len(r)}; median gain {r.gain.median():.4f}")
    print(f"B tasks where the spatial reader beats permuted coordinates at p < 0.05: {int((r.spatial_p < 0.05).sum())} of {len(r)}; {len(r) * 0.05:.1f} expected by chance")
    print("B mean AUC over tasks by (tau, l)\n" + r[[c for c in r.columns if re.match(r"t.+_l\d", c)]].mean().round(4).to_string())


def pilot_c(Y, X, meta, tiles, folds, only, K=16, n_comp=32, shrink=20.0):
    pids = meta.index.values
    d = X.shape[1]
    per_fold = {}
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        rng = np.random.default_rng(SEED + int(f))
        sample = np.concatenate([tiles[p][0][rng.choice(len(tiles[p][0]), min(600, len(tiles[p][0])), replace=False)] for p in pids[tr]])
        km = MiniBatchKMeans(K, random_state=SEED, n_init=5, batch_size=4096).fit(sample)
        H, M, A = np.zeros((len(pids), K)), np.zeros((len(pids), K * d), np.float32), np.zeros((len(pids), K * K), np.float32)
        for i, p in enumerate(pids):
            x, g = tiles[p]
            c = km.predict(x)
            H[i] = np.bincount(c, minlength=K) / len(c)
            for k in np.unique(c):
                # Shrunk toward the prototype, so a rare prototype cannot speak with a noisy mean.
                M[i, k * d:(k + 1) * d] = (x[c == k] - km.cluster_centers_[k]).sum(0) / ((c == k).sum() + shrink)
            lookup = {tuple(v): cc for v, cc in zip(g, c)}
            for (u, v), cu in zip(g, c):
                for du, dv in ((1, 0), (0, 1)):
                    cv = lookup.get((u + du, v + dv))
                    if cv is not None:
                        A[i, cu * K + cv] += 1
                        A[i, cv * K + cu] += 1
            A[i] /= max(A[i].sum(), 1)
            # Remove the adjacency that composition alone predicts, and keep the symmetric difference.
            A[i] -= np.outer(H[i], H[i]).ravel().astype(np.float32)
        Hc = np.c_[H, np.ones(len(H))]
        residual = lambda Z: Z - Hc @ np.linalg.lstsq(Hc[tr], Z[tr], rcond=1e-6)[0]
        per_fold[int(f)] = dict(tr=tr, te=te, H=H, M=PCA(n_comp, random_state=SEED).fit(residual(M)[tr]).transform(residual(M)), A=PCA(n_comp, random_state=SEED).fit(residual(A)[tr]).transform(residual(A)))
        print("C fold", f, flush=True)
    rows = []
    for t in Y.columns:
        lab = Y[t].values
        aucs = {k: [] for k in ("mean", "comp", "comp+morph", "comp+arrange", "comp+morph+arrange")}
        for f, pf in per_fold.items():
            if only.get(t, f) != f:
                continue
            tr, te = pf["tr"] & ~np.isnan(lab), pf["te"] & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 3 or (lab[te] == 0).sum() < 3 or min((lab[tr] == 1).sum(), (lab[tr] == 0).sum()) < 10:
                continue
            sets = {"mean": X, "comp": pf["H"], "comp+morph": np.c_[pf["H"], pf["M"]], "comp+arrange": np.c_[pf["H"], pf["A"]], "comp+morph+arrange": np.c_[pf["H"], pf["M"], pf["A"]]}
            for name, Z in sets.items():
                Zs = (Z - Z[tr].mean(0)) / (Z[tr].std(0) + 1e-9)
                w, _ = evidence_fit(Zs[tr], lab[tr] * 2 - 1)
                aucs[name].append(roc_auc_score(lab[te], Zs[te] @ w))
        if aucs["mean"]:
            rows.append(dict(task=t, folds=len(aucs["mean"]), **{k: float(np.mean(v)) for k, v in aucs.items()}))
    r = pd.DataFrame(rows)
    if r.empty:
        print("no task had enough labels for this pilot")
        return
    r["morph_adds"] = r["comp+morph"] - r["comp"]
    r["arrange_adds"] = r["comp+arrange"] - r["comp"]
    r["arrange_over_morph"] = r["comp+morph+arrange"] - r["comp+morph"]
    r.to_csv(os.path.join(OUT, "pilot_c.tsv"), sep="\t", index=False)
    print("\nC fingerprint, whole-site AUC per fold, averaged\n" + r.round(3).sort_values("morph_adds").to_string())
    print(f"C morphology adds >= 0.05 on {int((r.morph_adds >= 0.05).sum())} tasks; composition AUC >= 0.6 and morphology adds < 0.01 on {int(((r.comp >= 0.6) & (r.morph_adds < 0.01)).sum())}; arrangement adds >= 0.02 over comp+morph on {int((r.arrange_over_morph >= 0.02).sum())}")


def main():
    pd.set_option("display.width", 240, "display.max_rows", 400, "display.max_columns", 60, "display.max_colwidth", 60)
    meta, X, tiles = load_slides()
    print("patients with features", len(meta), "sites", meta.site.nunique(), "median tiles", meta.n.median(), flush=True)
    folds = make_folds(meta)
    sites = meta.site.values
    print("fold sizes", np.bincount(folds).tolist())
    Y, fam, only = build_tasks(meta, folds)
    which = sys.argv[1:] or ["spectrum", "a", "c", "b"]
    if "spectrum" in which:
        spectrum(X, Y, fam, only, folds)
    if "a" in which:
        pilot_a(X, Y, fam, only, folds, sites)
    if "c" in which:
        pilot_c(Y, X, meta, tiles, folds, only)
    if "b" in which:
        pilot_b(Y, X, meta, tiles, folds, only, sites)


if __name__ == "__main__":
    main()
