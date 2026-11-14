#!/usr/bin/env python
"""Pilots for expert concept directions on TCGA-CRC CONCH v1.5 tiles. Criteria fixed before any result was seen.

Source patients (concept and RNA labels) and support patients (K target labels) come from different training
sites, and the test site is a third group, so a new cohort's situation is imitated: no auxiliary labels on the
target's patients.

P. Priors. w ~ N(0, rho*C + (1-rho)*I) with C from concepts, NCT tile labels, RNA modules, or a hybrid, against
   ridge. NCT directions come from another dataset's tile annotations, with no report and no TCGA patient.
   PASS for concepts: family-balanced gain over ridge >= 0.02 at some K in {4,8,16} and above the 95th
   percentile of random subspaces with the same singular values.
   Direct comparison with RNA is reported either way: if RNA wins everywhere and the hybrid adds nothing,
   concepts are not the better prior.
R. Concept readers. A direction and a temperature, alternating softmax(a/tau) slide vectors and a closed-form
   fit, with scores scaled by the tile-level spread so tau means the same across concepts. tau is chosen on
   training sites only. The effective tile share is reported because tau alone proves nothing about focality.
   PASS: a focal concept gains >= 0.03 over mean pooling with an interval above 0 at an effective share under
   10%, while diffuse concepts choose a larger share. Without tile review by a pathologist, a pass shows a
   reader tied to the label, not that it reads the lesion.
M. Missing labels. Train LVI from report labels with silence dropped or silence as negative, test on BioTab.
V. Subspace audit. AUC from the concept span and after removing what concept scores linearly predict, against
   spectrum-matched random spans. Each space refits its own regularisation, so this is not a signal fraction.
S. Does position within the tumour add to appearance? Tiles get NCT compartment labels, and tumour tiles split
   into core and border (touching non-tumour tissue). The embedding itself is not changed.
   PASS: core+border gains >= 0.02 over tumour-only pooling and beats within-slide shuffled core/border labels
   (p < 0.05) on >= 3 tasks beyond the number expected by chance. Compartment labels are not validated on slides.

A pass only keeps the idea alive: one cancer, weak labels.
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea_pilot as ip

MM = ip.MM
SEED = ip.SEED
OUT = ip.OUT
TAUS = (np.inf, 1.0, 0.7, 0.5)
RANDOM_DRAWS = 100
REPS = 5
ITERS = 3
FOCAL = ("lvi", "venous_invasion", "perineural_invasion", "rc_lvi", "rc_venous", "rc_pni")


def build_concepts(index, min_class=15):
    c = pd.read_csv(os.path.join(MM, "clinical.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("patient_id").reindex(index).fillna("")
    num = lambda s: pd.to_numeric(s.replace("", np.nan), errors="coerce")
    y = {k: num(c[k]) for k in ("lvi", "venous_invasion", "perineural_invasion", "mucinous")}
    rc = pd.read_csv(os.path.join(MM, "report_concepts.tsv"), sep="\t").set_index("patient_id").reindex(index).drop(columns="source")
    rep = pd.read_csv(os.path.join(MM, "report_fields.tsv"), sep="\t", dtype=str, keep_default_na=False).drop_duplicates("patient_id").set_index("patient_id").reindex(index).fillna("")
    y["rc_poorly_diff"] = (rep.grade_mention == "poor").astype(float).where(rep.grade_mention != "")
    for col in rc.columns:
        y[col] = rc[col]
    y = pd.DataFrame(y)
    keep = [k for k in y.columns if min((y[k] == 1).sum(), (y[k] == 0).sum()) >= min_class]
    print("concepts kept\n", pd.DataFrame(dict(pos=(y[keep] == 1).sum(), neg=(y[keep] == 0).sum(), blank=y[keep].isna().sum())).to_string())
    print("dropped for too few labels", [k for k in y.columns if k not in keep])
    return y[keep]


def split_sites(meta, train, seed):
    """Half of the training sites give source labels, the other half give support patients."""
    part = ip.make_folds(meta[train], 2, reserved=())
    idx = np.where(train)[0]
    source, support = np.zeros(len(meta), bool), np.zeros(len(meta), bool)
    source[idx[part == seed % 2]] = True
    support[idx[part != seed % 2]] = True
    return source, support


def spectrum_matched(W, rng):
    """Random directions with the same singular values as W, so only the directions differ."""
    S = np.linalg.svd(W, compute_uv=False)
    Q = np.linalg.qr(rng.normal(size=(W.shape[1], len(S))))[0]
    return (Q * S).T


def tile_scale(pids, tiles, w, mu, sd, rng, per=200):
    a = []
    for p in pids:
        x = tiles[p][0]
        a.append((((x[rng.choice(len(x), min(per, len(x)), replace=False)] - mu) / sd) @ w))
    return np.std(np.concatenate(a)) + 1e-9


def slide_vectors(pids, tiles, w, mu, sd, scale, tau):
    out, shares = [], []
    for p in pids:
        x = (tiles[p][0] - mu) / sd
        a = (x @ w) / scale / tau
        k = np.exp(a - a.max())
        k /= k.sum()
        out.append(k @ x)
        shares.append(1 / (k ** 2).sum() / len(k))
    return np.array(out), float(np.median(shares))


def fit_reader(X, tiles, pids, y, tau, rng):
    """Standardisation comes only from the patients given. tau=inf stops at the mean-pool fit."""
    mu, sd = X.mean(0), X.std(0).mean()
    w, _ = ip.evidence_fit((X - mu) / sd, y * 2 - 1)
    scale = tile_scale(pids, tiles, w, mu, sd, rng)
    share = 1.0
    if not np.isinf(tau):
        for _ in range(ITERS):
            V, share = slide_vectors(pids, tiles, w, mu, sd, scale, tau)
            w, _ = ip.evidence_fit(V, y * 2 - 1)
            scale = tile_scale(pids, tiles, w, mu, sd, rng)
    return dict(w=w, mu=mu, sd=sd, scale=scale, tau=tau, share=share)


def read_score(pids, tiles, r):
    return np.array([ip.lse((((tiles[p][0] - r["mu"]) / r["sd"]) @ r["w"]) / r["scale"], r["tau"]) for p in pids])


def reader_task(t, C, X, meta, tiles, folds):
    rng = np.random.default_rng(SEED)
    lab = C[t].values
    pids = meta.index.values
    evals, chosen = [], []
    for f in np.unique(folds):
        tr, te = (folds != f) & ~np.isnan(lab), (folds == f) & ~np.isnan(lab)
        if (lab[te] == 1).sum() < 3 or (lab[te] == 0).sum() < 3 or min((lab[tr] == 1).sum(), (lab[tr] == 0).sum()) < 10:
            continue
        part = ip.make_folds(meta[tr], 3, reserved=())
        idx = np.where(tr)[0]
        inner = np.full((3, len(TAUS)), np.nan)
        for k in range(3):
            a, b = idx[part != k], idx[part == k]
            if (lab[b] == 1).sum() < 2 or (lab[b] == 0).sum() < 2 or min((lab[a] == 1).sum(), (lab[a] == 0).sum()) < 5:
                continue
            for j, tau in enumerate(TAUS):
                inner[k, j] = roc_auc_score(lab[b], read_score(pids[b], tiles, fit_reader(X[a], tiles, pids[a], lab[a], tau, rng)))
        score = np.nanmean(inner, 0)
        if np.isnan(score).all():
            continue
        best = int(np.nanargmax(score))
        out, shares = {}, {}
        for tau in TAUS:
            r = fit_reader(X[tr], tiles, pids[tr], lab[tr], tau, rng)
            out[tau], shares[tau] = read_score(pids[te], tiles, r), r["share"]
        chosen.append((float(TAUS[best]), round(shares[TAUS[best]], 4)))
        evals.append(dict(y=lab[te], mean=out[np.inf], nested=out[TAUS[best]], all=out, shares=shares))
    if not evals:
        return None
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
    res = dict(task=t, focal=t in FOCAL, folds=len(evals), n=int(sum(len(e["y"]) for e in evals)), mean_auc=np.mean([ip.fold_auc(e["y"], e["mean"]) for e in evals]), nested_auc=np.mean([ip.fold_auc(e["y"], e["nested"]) for e in evals]), lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)), chosen_tau_share=str(chosen))
    for tau in TAUS:
        res[f"auc_tau{tau}"] = np.mean([ip.fold_auc(e["y"], e["all"][tau]) for e in evals])
        res[f"share_tau{tau}"] = np.median([e["shares"][tau] for e in evals])
    return res


def pilot_readers(C, X, meta, tiles, folds):
    out = Parallel(n_jobs=int(os.environ.get("LSB_DJOB_NUMPROC", 4)), backend="threading")(delayed(reader_task)(t, C, X, meta, tiles, folds) for t in C.columns)
    r = pd.DataFrame([o for o in out if o])
    if r.empty:
        print("no task had enough labels for this pilot")
        return
    r["gain"] = r.nested_auc - r.mean_auc
    r.to_csv(os.path.join(OUT, "concept_readers.tsv"), sep="\t", index=False)
    print("\nR concept readers, whole-site AUC per fold, averaged\n" + r.round(3).sort_values("gain", ascending=False).to_string())


def load_nct():
    p = os.path.join(OUT, "nct_directions.npz")
    if not os.path.exists(p):
        print("NCT directions missing: those arms are skipped")
        return None
    z = np.load(p, allow_pickle=True)
    print("NCT directions", list(z["classes"]))
    return z["W"]


def pilot_prior(C, Y, fam, only, X, meta, folds):
    nct = load_nct()
    rng = np.random.default_rng(SEED)
    d = X.shape[1]
    skip = set(C.columns) | {"poorly_diff_report", "rc_poorly_diff"}
    rows = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        source, support = split_sites(meta, train, int(f))
        mu, sd = X[source | support].mean(0), X[source | support].std(0).mean()
        Xs = (X - mu) / sd
        concept = np.array(list(ip.source_weights(Xs, C, source, list(C.columns)).values()))
        cols = ip.tasks_in(Y, only, f)
        rna_tasks = [t for t in cols if t.startswith("rna")]
        rna_all = ip.source_weights(Xs, Y, source, rna_tasks)
        if len(concept) < 3 or len(rna_all) < 3:
            continue
        H = {"concept_rho0.5": ip.prior_half(concept, 0.5, d), "concept_rho0.9": ip.prior_half(concept, 0.9, d), "concept_hard": ip.prior_half(concept, 0.999, d)}
        rand_c = [ip.prior_half(spectrum_matched(concept, rng), 0.9, d) for _ in range(RANDOM_DRAWS)]
        if nct is not None:
            H["nct_rho0.9"] = ip.prior_half(nct, 0.9, d)
            H["nct_hard"] = ip.prior_half(nct, 0.999, d)
        print(f"P fold {f}: source {source.sum()} support {support.sum()} test {test.sum()}; {len(concept)} concept and {len(rna_all)} RNA directions", flush=True)
        for t in cols:
            if t in skip:
                continue
            lab = Y[t].values
            pos, neg = np.where(support & (lab == 1))[0], np.where(support & (lab == 0))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 5 or (lab[te] == 0).sum() < 5:
                continue
            # RNA tasks in the target's own family are not sources for that target.
            rna = np.array([w for k, w in rna_all.items() if fam[k] != fam[t]])
            if len(rna) < 3:
                continue
            Hr = ip.prior_half(rna, 0.9, d)
            Hb = ip.prior_half(np.r_[concept, rna], 0.9, d)
            for K in ip.KS:
                if min(len(pos), len(neg)) < K:
                    continue
                for rep in range(REPS):
                    idx = np.r_[rng.choice(pos, K, replace=False), rng.choice(neg, K, replace=False)]
                    y = lab[idx] * 2 - 1
                    base = dict(fold=int(f), family=ip.report_family(fam[t]), task=t, K=K, rep=rep)
                    best_ev, best_auc = -np.inf, None
                    for arm, h in (("ridge", None), *H.items(), ("rna_rho0.9", Hr), ("hybrid_rho0.9", Hb)):
                        w, ev = ip.evidence_fit(Xs[idx], y, h)
                        auc = roc_auc_score(lab[te], Xs[te] @ w)
                        rows.append(dict(base, arm=arm, auc=auc))
                        if arm in ("ridge", "concept_rho0.5", "concept_rho0.9") and ev > best_ev:
                            best_ev, best_auc = ev, auc
                    rows.append(dict(base, arm="concept_evidence", auc=best_auc))
                    for j, h in enumerate(rand_c):
                        w, _ = ip.evidence_fit(Xs[idx], y, h)
                        rows.append(dict(base, arm=f"random{j:03d}", auc=roc_auc_score(lab[te], Xs[te] @ w)))
    r = pd.DataFrame(rows)
    if r.empty:
        print("no task had enough labels for this pilot")
        return
    r.to_csv(os.path.join(OUT, "concept_prior.tsv.gz"), sep="\t", index=False)
    task = r.groupby(["K", "arm", "family", "task", "fold"]).auc.mean().groupby(["K", "arm", "family", "task"]).mean()
    fam_mean = task.groupby(["K", "arm", "family"]).mean().groupby(["K", "arm"]).mean().unstack("K")
    gain = fam_mean.sub(fam_mean.loc["ridge"], axis=1)
    rand = gain[gain.index.str.startswith("random")]
    print("\nP family-balanced gain over ridge\n" + gain[~gain.index.str.startswith("random")].round(4).to_string())
    print("spectrum-matched random subspaces of the concept prior, rho 0.9\n" + pd.DataFrame(dict(mean=rand.mean(), p95=rand.quantile(0.95))).round(4).to_string())
    byfam = task.groupby(["K", "arm", "family"]).mean().loc[8].unstack(0)
    arms = [a for a in ("concept_rho0.5", "concept_rho0.9", "concept_hard", "concept_evidence", "nct_rho0.9", "nct_hard", "rna_rho0.9", "hybrid_rho0.9") if a in byfam.columns]
    print("\nP K=8 gain over ridge by family\n" + byfam.sub(byfam["ridge"], axis=0)[arms].round(3).to_string())


def pilot_missing(C, X, meta, folds):
    if "rc_lvi" not in C or "lvi" not in C:
        print("M skipped: labels missing")
        return
    truth = C["lvi"].values
    rows = []
    for name, label in (("biotab_lvi", truth), ("report_silence_dropped", C["rc_lvi"].values), ("report_silence_negative", np.nan_to_num(C["rc_lvi"].values, nan=0.0))):
        aucs = []
        for f in np.unique(folds):
            tr, te = (folds != f) & ~np.isnan(label), (folds == f) & ~np.isnan(truth)
            if (truth[te] == 1).sum() < 3 or (truth[te] == 0).sum() < 3 or min((label[tr] == 1).sum(), (label[tr] == 0).sum()) < 10:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0).mean()
            w, _ = ip.evidence_fit((X[tr] - mu) / sd, label[tr] * 2 - 1)
            aucs.append(roc_auc_score(truth[te], ((X[te] - mu) / sd) @ w))
        rows.append(dict(train_label=name, folds=len(aucs), auc_on_biotab=np.mean(aucs) if aucs else np.nan))
    print("\nM LVI direction tested on the BioTab field at held-out sites\n" + pd.DataFrame(rows).round(3).to_string())


def pilot_audit(C, Y, fam, only, X, meta, folds):
    rng = np.random.default_rng(SEED)
    skip = set(C.columns) | {"poorly_diff_report", "rc_poorly_diff"}
    rows = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        source, support = split_sites(meta, train, int(f))
        mu, sd = X[source | support].mean(0), X[source | support].std(0).mean()
        Xs = (X - mu) / sd
        W = np.array(list(ip.source_weights(Xs, C, source, list(C.columns)).values()))
        if len(W) < 3:
            continue
        U, S, _ = np.linalg.svd(W.T, full_matrices=False)
        U = U[:, S > S[0] * 1e-3]
        randoms = [np.linalg.svd(spectrum_matched(W, rng).T, full_matrices=False)[0][:, :U.shape[1]] for _ in range(50)]

        def erase(Q):
            s = Xs @ Q
            A = np.c_[s, np.ones(len(s))]
            return Xs - A @ np.linalg.lstsq(A[source | support], Xs[source | support], rcond=1e-6)[0]

        spaces = {"concept_only": Xs @ U, "erased": erase(U)}
        spaces_r = [(Xs @ Q, erase(Q)) for Q in randoms]
        for t in ip.tasks_in(Y, only, f):
            if t in skip:
                continue
            lab = Y[t].values
            tr, te = support & ~np.isnan(lab), test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 5 or (lab[te] == 0).sum() < 5 or min((lab[tr] == 1).sum(), (lab[tr] == 0).sum()) < 10:
                continue
            y = lab[tr] * 2 - 1
            fit = lambda Z: roc_auc_score(lab[te], Z[te] @ ip.evidence_fit(Z[tr], y)[0])
            ro = np.array([fit(a) for a, _ in spaces_r])
            re = np.array([fit(b) for _, b in spaces_r])
            rows.append(dict(task=t, family=ip.report_family(fam[t]), fold=int(f), full=fit(Xs), concept_only=fit(spaces["concept_only"]), random_only_mean=ro.mean(), random_only_p95=np.percentile(ro, 95), erased=fit(spaces["erased"]), random_erased_mean=re.mean(), random_erased_p5=np.percentile(re, 5)))
    r = pd.DataFrame(rows)
    if r.empty:
        print("no task had enough labels for this pilot")
        return
    r.to_csv(os.path.join(OUT, "concept_audit.tsv"), sep="\t", index=False)
    print("\nV subspace audit, whole-site AUC averaged over folds and tasks\n" + r.groupby("family").mean(numeric_only=True).drop(columns="fold").round(3).to_string())


def compartments(pids, tiles, nct):
    """Per tile: compartment and, for tumour tiles, whether a neighbouring tile is non-tumour tissue."""
    names = list(nct["classes_all"])
    tum, stroma, back = names.index("TUM"), names.index("STR"), names.index("BACK")
    out = {}
    for p in pids:
        x, g = tiles[p]
        cls = (((x - nct["mu"]) / nct["sd"]) @ nct["W_all"].T).argmax(1)
        lookup = {tuple(v): c for v, c in zip(g, cls)}
        border = np.zeros(len(x), bool)
        for i, ((u, v), c) in enumerate(zip(g, cls)):
            if c != tum:
                continue
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    n = lookup.get((u + du, v + dv))
                    if n is not None and n not in (tum, back):
                        border[i] = True
        out[p] = dict(tum=cls == tum, stroma=cls == stroma, border=border)
    return out


def mean_or_nan(x, mask, d):
    return x[mask].mean(0) if mask.sum() >= 5 else np.full(d, np.nan)


def pilot_space(Y, only, X, meta, tiles, folds):
    p = os.path.join(OUT, "nct_directions.npz")
    if not os.path.exists(p):
        print("S skipped: NCT directions missing")
        return
    nct = dict(np.load(p, allow_pickle=True))
    pids = meta.index.values
    d = X.shape[1]
    comp = compartments(pids, tiles, nct)
    shares = pd.DataFrame({q: dict(tumour=c["tum"].mean(), border_of_tumour=c["border"].sum() / max(c["tum"].sum(), 1), stroma=c["stroma"].mean()) for q, c in comp.items()}).T
    print("\nS compartment shares per slide, by quartile\n" + shares.describe().round(3).to_string())
    print(f"S slides with under 5 tumour tiles: {int((np.array([c['tum'].sum() for c in comp.values()]) < 5).sum())} of {len(comp)}")

    def features(seed=None):
        rng = None if seed is None else np.random.default_rng(seed)
        tumour, core, border, stroma = [], [], [], []
        for q in pids:
            x, c = tiles[q][0], comp[q]
            b = c["border"].copy()
            if rng is not None:
                i = np.where(c["tum"])[0]
                b[i] = rng.permutation(b[i])
            tumour.append(mean_or_nan(x, c["tum"], d))
            border.append(mean_or_nan(x, b, d))
            core.append(mean_or_nan(x, c["tum"] & ~b, d))
            stroma.append(mean_or_nan(x, c["stroma"], d))
        return np.array(tumour), np.array(core), np.array(border), np.array(stroma)

    def ready(Z, tr):
        """Standardise on training patients; a missing compartment becomes the training mean, so zero."""
        mu = np.nanmean(Z[tr], 0)
        Zs = (Z - mu) / (np.nanstd(Z[tr], 0).mean() + 1e-9)
        return np.nan_to_num(Zs)

    T, C_, B, S = features()
    perms = [features(seed=SEED + i) for i in range(20)]
    rows = []
    for t in Y.columns:
        lab = Y[t].values
        res = {k: [] for k in ("mean", "tumour", "tumour+stroma", "core+border", "core+border+stroma")}
        null = [[] for _ in perms]
        for f in np.unique(folds):
            if only.get(t, f) != f:
                continue
            tr, te = (folds != f) & ~np.isnan(lab), (folds == f) & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 3 or (lab[te] == 0).sum() < 3 or min((lab[tr] == 1).sum(), (lab[tr] == 0).sum()) < 10:
                continue
            y = lab[tr] * 2 - 1

            def auc(Z):
                Zs = ready(Z, tr)
                return roc_auc_score(lab[te], Zs[te] @ ip.evidence_fit(Zs[tr], y)[0])

            res["mean"].append(auc(X))
            res["tumour"].append(auc(T))
            res["tumour+stroma"].append(auc(np.c_[T, S]))
            res["core+border"].append(auc(np.c_[C_, B]))
            res["core+border+stroma"].append(auc(np.c_[C_, B, S]))
            for j, (_, c2, b2, _) in enumerate(perms):
                null[j].append(auc(np.c_[c2, b2]))
        if res["mean"]:
            row = dict(task=t, folds=len(res["mean"]), **{k: float(np.mean(v)) for k, v in res.items()})
            nulls = [float(np.mean(v)) for v in null]
            row["shuffled_core_border"] = float(np.mean(nulls))
            row["space_p"] = (1 + sum(n >= row["core+border"] for n in nulls)) / (1 + len(nulls))
            rows.append(row)
    r = pd.DataFrame(rows)
    if r.empty:
        print("no task had enough labels for this pilot")
        return
    r["tumour_over_mean"] = r["tumour"] - r["mean"]
    r["space_adds"] = r["core+border"] - r["tumour"]
    r.to_csv(os.path.join(OUT, "concept_space.tsv"), sep="\t", index=False)
    print("\nS appearance against position, whole-site AUC\n" + r.round(3).sort_values("space_adds", ascending=False).to_string())
    print(f"S space adds >= 0.02 and p < 0.05 on {int(((r.space_adds >= 0.02) & (r.space_p < 0.05)).sum())} of {len(r)} tasks; {len(r) * 0.05:.1f} expected at p < 0.05 by chance. Median tumour-only minus mean {r.tumour_over_mean.median():.4f}")


def main():
    pd.set_option("display.width", 240, "display.max_rows", 400, "display.max_columns", 60, "display.max_colwidth", 60)
    meta, X, tiles = ip.load_slides()
    folds = ip.make_folds(meta)
    print("patients", len(meta), "fold sizes", np.bincount(folds).tolist(), flush=True)
    C = build_concepts(meta.index)
    Y, fam, only = ip.build_tasks(meta, folds)
    which = sys.argv[1:] or ["m", "s", "v", "p", "r"]
    if "m" in which:
        pilot_missing(C, X, meta, folds)
    if "s" in which:
        pilot_space(Y, only, X, meta, tiles, folds)
    if "v" in which:
        pilot_audit(C, Y, fam, only, X, meta, folds)
    if "p" in which:
        pilot_prior(C, Y, fam, only, X, meta, folds)
    if "r" in which:
        pilot_readers(C, X, meta, tiles, folds)


if __name__ == "__main__":
    main()
