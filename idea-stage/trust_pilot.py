#!/usr/bin/env python
"""Real-data check of prior trust on TCGA-CRC mean-pooled CONCH v1.5. Criteria fixed before any result was seen.

For each target task, the prior comes from other tasks' weights on source sites, with the target's family held
out. n patients from support sites give the target labels, at the task's natural prevalence, not k per class.
A third group of sites is the test set. Trust is a mixture over rho weighted by a pseudo-evidence (Gaussian likelihood,
scale maximised for each rho), so this is empirical Bayes, not a true posterior. Random priors with the same spectrum
act as the null. Both raw and whitened spaces run; whitening uses slide means of training patients only.
This is also the first version of the transfer matrix: the paired gain of a prior over ridge at a fixed patient budget.
All RNA modules count as one family, and module definitions use all training patients' RNA, outside the label budget.
A draw with one class only counts as a failure with AUC 0.5 for every arm, so rare tasks are not flattered by skipping.

KILL unless all hold:
 1. Coverage: per task, E[rho] tracks the real paired gain of fixed rho=0.9 over ridge, Spearman >= 0.3 with a task
    bootstrap interval above 0, at some n <= 100.
 2. Gain: at n <= 100 the mixture beats tuned ridge by >= 0.01 median AUC, or cuts the worst 10% regret by >= 50%
    relative to fixed rho=0.9.
 3. Null: the real mixture beats the random-prior mixture.
One cancer on pooled tissue, so a pass only keeps the idea alive and says nothing about cancer-agnostic use.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idea_pilot as ip

OUT, SEED = ip.OUT, ip.SEED
SIZES = (20, 50, 100)
REPS = 30
RHOS = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 0.99])
NULLS = 5


def spectrum_matched(W, rng):
    S = np.linalg.svd(W, compute_uv=False)
    Q = np.linalg.qr(rng.normal(size=(W.shape[1], len(S))))[0]
    return (Q * S).T


def halves(W, d):
    return [None] + [ip.prior_half(W, r, d) for r in RHOS[1:]]


def mixture(Xs, idx, y, te, H, lab):
    fits = [ip.evidence_fit(Xs[idx], y, h) for h in H]
    ev = np.array([f[1] for f in fits])
    post = np.exp(ev - ev.max())
    post /= post.sum()
    scores = np.array([Xs[te] @ f[0] for f in fits])
    aucs = [roc_auc_score(lab[te], s) for s in scores]
    return float(post @ RHOS), roc_auc_score(lab[te], post @ scores), aucs


def run(space, X, Y, fam, only, sites, meta, folds):
    rng = np.random.default_rng(SEED)
    null_rng = np.random.default_rng(SEED + 1)
    d = X.shape[1]
    rows = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        part = ip.make_folds(ip.meta_of(sites, train), 2, reserved=())
        idx_tr = np.where(train)[0]
        source, support = np.zeros(len(X), bool), np.zeros(len(X), bool)
        source[idx_tr[part == int(f) % 2]] = True
        support[idx_tr[part != int(f) % 2]] = True
        mu = X[train].mean(0)
        if space == "whitened":
            # Slide-level covariance with shrinkage; test patients are not used.
            vals, vecs = np.linalg.eigh(np.cov((X[train] - mu).T))
            floor = vals[vals > 0].mean() * 0.05
            T = vecs / np.sqrt(np.clip(vals, 0, None) + floor) @ vecs.T
            Xs = (X - mu) @ T
        else:
            Xs = (X - mu) / X[train].std(0).mean()
        cols = ip.tasks_in(Y, only, f)
        cache = {}
        group = lambda t: ip.report_family(fam[t])
        for family in sorted({group(t) for t in cols}):
            W = np.array(list(ip.source_weights(Xs, Y, source, [t for t in cols if group(t) != family]).values()))
            if len(W) >= 8:
                cache[family] = (halves(W, d), [halves(spectrum_matched(W, null_rng), d) for _ in range(NULLS)])
        for t in cols:
            if group(t) not in cache:
                continue
            lab = Y[t].values
            pool = np.where(support & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < 8 or (lab[te] == 0).sum() < 8:
                continue
            H, nulls = cache[group(t)]
            for n in SIZES:
                if len(pool) < n or min((lab[pool] == 1).sum(), (lab[pool] == 0).sum()) < 3:
                    continue
                for rep in range(REPS):
                    idx = rng.choice(pool, n, replace=False)
                    base = dict(space=space, fold=int(f), family=group(t), task=t, n=n, rep=rep)
                    if len(np.unique(lab[idx])) < 2:
                        rows.append(dict(base, e_rho=0.0, ridge=0.5, fixed90=0.5, bma=0.5, e_rho_null=0.0, bma_null=0.5, oracle=0.5, failed=1))
                        continue
                    y = lab[idx] * 2 - 1
                    e_rho, bma, aucs = mixture(Xs, idx, y, te, H, lab)
                    e_null, bma_null, _ = mixture(Xs, idx, y, te, nulls[rep % NULLS], lab)
                    rows.append(dict(base, e_rho=e_rho, ridge=aucs[0], fixed90=aucs[4], bma=bma, e_rho_null=e_null, bma_null=bma_null, oracle=max(aucs), failed=0))
        print(space, "fold", f, "rows", len(rows), flush=True)
    return rows


def report(r):
    rng = np.random.default_rng(SEED)
    # One row per task and n: repeats -> fold -> task.
    t = r.groupby(["space", "n", "family", "task", "fold"]).mean(numeric_only=True).drop(columns="rep").groupby(["space", "n", "family", "task"]).mean().reset_index()
    t["fixed_gain"] = t.fixed90 - t.ridge
    t["bma_gain"] = t.bma - t.ridge
    t["null_gain"] = t.bma_null - t.ridge
    t["bma_regret"] = t.oracle - t.bma
    t["fixed_regret"] = t.oracle - t.fixed90
    for (space, n), g in t.groupby(["space", "n"]):
        rho = spearmanr(g.e_rho, g.fixed_gain).statistic
        boots = []
        fams = g.family.unique()
        for _ in range(1000):
            # Resample families, because RNA modules and related genes are not independent tasks.
            b = pd.concat([g[g.family == x] for x in rng.choice(fams, len(fams))])
            boots.append(spearmanr(b.e_rho, b.fixed_gain).statistic)
        worst = lambda v: np.sort(v)[-max(1, len(v) // 10):].mean()
        print(f"\n{space} n={n}: tasks {len(g)}; Spearman E[rho] vs fixed gain {rho:.3f} [{np.nanpercentile(boots, 2.5):.3f}, {np.nanpercentile(boots, 97.5):.3f}]; "
              f"median gain bma {g.bma_gain.median():+.4f}, fixed {g.fixed_gain.median():+.4f}, null bma {g.null_gain.median():+.4f}; "
              f"worst-10% regret bma {worst(g.bma_regret.values):.3f}, fixed {worst(g.fixed_regret.values):.3f}; share of tasks with negative gain bma {(g.bma_gain < 0).mean():.2f}, fixed {(g.fixed_gain < 0).mean():.2f}; failed draws {g.failed.mean():.3f}")
    fam = t.groupby(["space", "n", "family"])[["ridge", "fixed_gain", "bma_gain", "null_gain", "e_rho"]].mean().round(3)
    print("\nby family\n" + fam.to_string())
    t.to_csv(os.path.join(OUT, "trust_tasks.tsv"), sep="\t", index=False)


def main():
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    meta, X, _ = ip.load_slides()
    folds = ip.make_folds(meta)
    sites = meta.site.values
    print("patients", len(meta), "fold sizes", np.bincount(folds).tolist(), flush=True)
    Y, fam, only = ip.build_tasks(meta, folds)
    rows = []
    for space in ("raw", "whitened"):
        rows += run(space, X, Y, fam, only, sites, meta, folds)
    if not rows:
        print("no task had enough labels for this pilot")
        return
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "trust_pilot.tsv.gz"), sep="\t", index=False)
    report(r)


if __name__ == "__main__":
    main()
