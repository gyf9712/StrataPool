#!/usr/bin/env python
"""Explicit cell features against frozen FM embeddings on TCGA-CRC. Protocol: CELL_VS_EMBEDDING_PROTOCOL.md, fixed before results.

Every arm uses the same patients, whole-site folds, patient budgets and evidence ridge. Budgets are total patients at natural
prevalence; a draw with one class counts as AUC 0.5 for all arms, so rare tasks are not flattered. CONCH runs on its own patient
subset because extraction covers fewer slides. HoVer-Net is a generic model, so the cell arm is a lower bound for explicit features.
Primary analysis leaves out AA and AG, where HoVer-Net ran on images upsampled two-fold; all sites are reported as well.
"""
import os
import sys

import h5py
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea_pilot as ip

ROOT, SEED = ip.ROOT, ip.SEED
OUT = os.path.join(ROOT, "results/idea_pilot")
SIZES = (20, 50, 100, 200)
REPS = int(os.environ.get("CELL_REPS", 30))
DRAWS = 5
MIX = (0.1, 0.3, 1.0, 3.0, 10.0)


def load():
    z = np.load(os.path.join(ROOT, "data/features/uni2h/means.npz"), allow_pickle=True)
    uni = pd.DataFrame(z["X"], index=[str(n).upper() for n in z["names"]])
    uni = uni[~uni.index.duplicated()]
    cells = pd.read_csv(os.path.join(ROOT, "data/features/hovernet/cell_features.tsv"), sep="\t")
    cells["key"] = cells.slide.str.upper()
    cells = cells[cells.key.isin(uni.index)].copy()
    cells["case"] = cells.slide.str[:12]
    cells["dx"] = cells.slide.str.extract(r"-DX(\d+)")[0].astype(float)
    # One slide per patient: the lowest DX number, the same rule for all arms.
    cells = cells.sort_values(["case", "dx"]).drop_duplicates("case")
    cells["tss"] = cells.case.str[5:7]
    cells = cells[(cells.tss != "DM") & (cells.tissue_mm2 >= 10)]
    meta = pd.DataFrame(dict(site=cells.tss.values), index=["TCGA::" + c for c in cells.case])
    meta.index.name = "patient_id"
    c1_cols = [c for c in cells.columns if c.startswith("c1_")]
    c2_cols = [c for c in cells.columns if c.startswith("c2_")]
    C = cells[c1_cols + c2_cols].copy()
    print("patients", len(meta), "sites", meta.site.nunique(), "C1 dims", len(c1_cols), "C2 dims", len(c1_cols) + len(c2_cols), "columns with NaN", int(C.isna().any().sum()), flush=True)
    return meta, uni.loc[cells.key].values.astype(np.float64), C.values.astype(np.float64), len(c1_cols), list(C.columns), cells.key.values


def conch_means(keys):
    """CONCH means for the same slides where they were extracted; NaN rows otherwise, never a different slide of the patient."""
    t = pd.read_csv(os.path.join(OUT, "slides.tsv"), sep="\t")
    path = dict(zip(t.slide_id.str.upper(), t.slide_key))
    rows = []
    for k in keys:
        p = os.path.join(OUT, "features/hest_physical/conch_v15", f"{path.get(k, '')}.h5")
        x = None
        if k in path and os.path.exists(p):
            try:
                with h5py.File(p, "r") as f:
                    x = np.squeeze(f["features"][:]).mean(0)
            except (OSError, KeyError):
                pass
        rows.append(x)
    good = [r for r in rows if r is not None]
    d = len(good[0]) if good else 768
    return np.array([r if r is not None else np.full(d, np.nan) for r in rows], np.float64)


def standardise(Z, fit):
    mu, sd = np.nanmean(Z[fit], 0), np.nanstd(Z[fit], 0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return np.nan_to_num((Z - mu) / sd)


def scale_block(Z, fit):
    """Centre and divide by one number, which keeps relative variance across embedding axes, as for mean + ridge."""
    return (Z - Z[fit].mean(0)) / (Z[fit].std(0).mean() + 1e-9)


def run_budget(Y, fam, only, folds, sites, E, C, n_c1, conch):
    rng = np.random.default_rng(SEED)
    null_rng = np.random.default_rng(SEED + 1)
    rows = []
    d_c2 = C.shape[1]
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        Es = scale_block(E, train)
        Cs = standardise(C, train)
        pca = PCA(min(d_c2, int(train.sum()) - 1), random_state=SEED).fit(Es[train])
        P = Es @ pca.components_.T
        arms = {"E_uni": Es, "E_pca": P, "C1": Cs[:, :n_c1], "C2": Cs}
        rand = [Es @ np.linalg.qr(null_rng.normal(size=(Es.shape[1], d_c2)))[0] for _ in range(DRAWS)]
        shuf = []
        for _ in range(DRAWS):
            perm = np.arange(len(Cs))
            for s in np.unique(sites):
                i = np.where(sites == s)[0]
                perm[i] = null_rng.permutation(i)
            shuf.append(Cs[perm])
        has_conch = ~np.isnan(conch).any(1)
        Cn = scale_block(np.nan_to_num(conch), train & has_conch)
        for t in ip.tasks_in(Y, only, f):
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            base = dict(fold=int(f), family=ip.report_family(fam[t]), task=t)
            for n in SIZES:
                if len(pool) < n:
                    continue
                for rep in range(REPS):
                    idx = rng.choice(pool, n, replace=False)
                    b = dict(base, n=n, rep=rep)
                    if len(np.unique(lab[idx])) < 2:
                        rows += [dict(b, arm=a, auc=0.5, failed=1) for a in ("E_uni", "E_pca", "C1", "C2", "M", "R", "S")]
                        continue
                    y = lab[idx] * 2 - 1
                    for a, Z in arms.items():
                        w, _ = ip.evidence_fit(Z[idx], y)
                        rows.append(dict(b, arm=a, auc=roc_auc_score(lab[te], Z[te] @ w), failed=0))
                    best, best_auc = -np.inf, None
                    for g in MIX:
                        Z = np.c_[Es, g * Cs]
                        w, ev = ip.evidence_fit(Z[idx], y)
                        if ev > best:
                            best, best_auc = ev, roc_auc_score(lab[te], Z[te] @ w)
                    rows.append(dict(b, arm="M", auc=best_auc, failed=0))
                    Z = rand[rep % DRAWS]
                    rows.append(dict(b, arm="R", auc=roc_auc_score(lab[te], Z[te] @ ip.evidence_fit(Z[idx], y)[0]), failed=0))
                    Z = shuf[rep % DRAWS]
                    rows.append(dict(b, arm="S", auc=roc_auc_score(lab[te], Z[te] @ ip.evidence_fit(Z[idx], y)[0]), failed=0))
                    # The same draw on patients with CONCH, compared only among themselves.
                    keep = idx[has_conch[idx]]
                    te2 = te & has_conch
                    if len(np.unique(lab[keep])) == 2 and (lab[te2] == 1).sum() >= 5 and (lab[te2] == 0).sum() >= 5:
                        y2 = lab[keep] * 2 - 1
                        for a, Z in (("sub_conch", Cn), ("sub_uni", Es), ("sub_C2", Cs)):
                            rows.append(dict(b, arm=a, auc=roc_auc_score(lab[te2], Z[te2] @ ip.evidence_fit(Z[keep], y2)[0]), failed=0))
        print("fold", f, "rows", len(rows), flush=True)
    return pd.DataFrame(rows)


def summarise(r):
    t = r.groupby(["n", "arm", "family", "task", "fold"]).auc.mean().groupby(["n", "arm", "family", "task"]).mean()
    famm = t.groupby(["n", "arm", "family"]).mean()
    tab = famm.groupby(["n", "arm"]).mean().unstack("arm").round(4)
    print("\nfamily-balanced AUC by patient budget\n" + tab.to_string())
    print("failed draws by n", r.groupby("n").failed.mean().round(3).to_dict())
    rng = np.random.default_rng(SEED)
    wide = famm.unstack("arm")
    print("\npaired differences, family bootstrap")
    for a, b in (("C2", "E_uni"), ("C1", "E_uni"), ("C2", "C1"), ("M", "E_uni"), ("M", "C2"), ("E_uni", "E_pca"), ("E_uni", "R"), ("C2", "S"), ("sub_C2", "sub_conch"), ("sub_uni", "sub_conch")):
        if a not in wide.columns or b not in wide.columns:
            continue
        for n, g in wide.groupby(level="n"):
            d = (g[a] - g[b]).dropna().values
            if not len(d):
                continue
            boots = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            print(f"  {a:9s} - {b:9s} n={n:3d}: {d.mean():+.4f} [{np.percentile(boots, 2.5):+.4f}, {np.percentile(boots, 97.5):+.4f}] over {len(d)} families")
    for n in (50, 100):
        if n in wide.index.get_level_values("n"):
            print(f"\nby family at n={n}\n" + wide.xs(n, level="n")[[c for c in ("E_uni", "E_pca", "C1", "C2", "M", "R", "S") if c in wide.columns]].round(3).to_string())
    return t


def what_is_lost(tag, E, C, names, folds):
    """Whole-site R2 of each cell feature from the embedding: what the embedding does not carry linearly."""
    rows = []
    for j, name in enumerate(names):
        y = C[:, j]
        ok = ~np.isnan(y)
        pred = np.full(len(y), np.nan)
        for f in np.unique(folds):
            tr, te = (folds != f) & ok, (folds == f) & ok
            if te.sum() < 5:
                continue
            Es = scale_block(E, tr)
            yt = (y[tr] - y[tr].mean()) / (y[tr].std() + 1e-9)
            w, _ = ip.evidence_fit(Es[tr], yt)
            pred[te] = (Es[te] @ w) * (y[tr].std() + 1e-9) + y[tr].mean()
        m = ok & ~np.isnan(pred)
        rows.append(dict(feature=name, r2=1 - ((y[m] - pred[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()))
    r = pd.DataFrame(rows).sort_values("r2")
    r.to_csv(os.path.join(OUT, f"cell_from_embedding_r2_{tag}.tsv"), sep="\t", index=False)
    print("\nwhole-site R2 of each cell feature from UNI2-h means: quartiles", r.r2.quantile([0.25, 0.5, 0.75]).round(3).to_dict())
    print("least recoverable\n" + r.head(15).round(3).to_string(index=False))
    print("most recoverable\n" + r.tail(10).round(3).to_string(index=False))


def stacked(A, B, y, tr, te, sites):
    """Test scores of A, and of B fitted to what cross-fitted A leaves. Inner folds hold out whole sites, as the outer ones do."""
    idx = np.where(tr)[0]
    groups = sites[idx]
    oof = np.zeros(len(idx))
    for fit, val in GroupKFold(min(5, len(np.unique(groups)))).split(idx, groups=groups):
        w, _ = ip.evidence_fit(A[idx[fit]], y[fit])
        oof[val] = y[fit].mean() + (A[idx[val]] - A[idx[fit]].mean(0)) @ w
    wa, _ = ip.evidence_fit(A[idx], y)
    wb, _ = ip.evidence_fit(B[idx], y - oof)
    return (A[te] - A[idx].mean(0)) @ wa, (B[te] - B[idx].mean(0)) @ wb


def incremental(tag, Y, fam, only, folds, sites, E, C):
    """Full training budget, both directions: what each block adds once the other has been used."""
    rows = []
    for t in Y.columns:
        lab = Y[t].values
        out = []
        for f in np.unique(folds):
            if only.get(t, f) != f:
                continue
            tr, te = (folds != f) & ~np.isnan(lab), (folds == f) & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8 or min((lab[tr] == 1).sum(), (lab[tr] == 0).sum()) < 10:
                continue
            Es, Cs = scale_block(E, tr), standardise(C, tr)
            y = lab[tr] * 2 - 1
            ec, ce = stacked(Es, Cs, y, tr, te, sites), stacked(Cs, Es, y, tr, te, sites)
            out.append((roc_auc_score(lab[te], ec[0]), roc_auc_score(lab[te], ec[0] + ec[1]), roc_auc_score(lab[te], ce[0]), roc_auc_score(lab[te], ce[0] + ce[1])))
        if out:
            m = np.mean(out, 0)
            rows.append(dict(task=t, family=ip.report_family(fam[t]), folds=len(out), E=m[0], E_plus_C=m[1], C=m[2], C_plus_E=m[3]))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, f"cell_embedding_incremental_{tag}.tsv"), sep="\t", index=False)
    g = r.groupby("family")[["E", "E_plus_C", "C", "C_plus_E"]].mean()
    g["cell_adds"], g["embedding_adds"] = g.E_plus_C - g.E, g.C_plus_E - g.C
    print("\nincremental, full training budget, by family\n" + g.round(3).to_string())
    print("family-balanced", g.mean().round(4).to_dict())


def site_decoding(meta, E, C):
    target = ["AA", "AG"] if meta.site.isin(["AA", "AG"]).any() else [meta.site.value_counts().index[0]]
    y = meta.site.isin(target).values.astype(int)
    for name, Z in (("UNI2-h", E), ("cell C2", np.nan_to_num(C))):
        scores = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Z, y):
            mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-9
            w, _ = ip.evidence_fit((Z[tr] - mu) / sd, y[tr] * 2.0 - 1)
            scores[te] = ((Z[te] - mu) / sd) @ w
        print(f"site {'+'.join(target)} decoded from {name}: AUC {roc_auc_score(y, scores):.3f}")


def analyse(tag, meta, E, C, n_c1, names, keys, folds):
    print(f"\n===== {tag}: patients {len(meta)}, sites {meta.site.nunique()}, fold sizes {np.bincount(folds).tolist()}", flush=True)
    Y, fam, only = ip.build_tasks(meta, folds)
    conch = conch_means(keys)
    print("patients with CONCH", int((~np.isnan(conch).any(1)).sum()), flush=True)
    site_decoding(meta, E, C)
    what_is_lost(tag, E, C, names, folds)
    incremental(tag, Y, fam, only, folds, meta.site.values, E, C)
    r = run_budget(Y, fam, only, folds, meta.site.values, E, C, n_c1, conch)
    if r.empty:
        print("no task had enough labels")
        return
    r.to_csv(os.path.join(OUT, f"cell_vs_embedding_{tag}.tsv.gz"), sep="\t", index=False)
    summarise(r)


def main():
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    meta, E, C, n_c1, names, keys = load()
    aperio = ~meta.site.isin(["AA", "AG"]).values
    m = meta[aperio]
    analyse("aperio", m, E[aperio], C[aperio], n_c1, names, keys[aperio], ip.make_folds(m, 4, ()))
    analyse("all", meta, E, C, n_c1, names, keys, ip.make_folds(meta))


if __name__ == "__main__":
    main()
