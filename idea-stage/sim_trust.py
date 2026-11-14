#!/usr/bin/env python
"""Can n patients estimate how much a source prior deserves trust? Synthetic, known answer. Run before any real data.

Features have a power-law spectrum (effective rank near 30 of 768). The true weight has a share c of its energy in
the source subspace, r dimensions, placed among the high-variance axes or at random. Labels follow a logistic model
with a set signal strength. A grid over rho gives the posterior of w ~ N(0, rho*C + (1-rho)*I).
KILL if at n=50 the Spearman between E[rho] and c is under 0.5, or if the Bayes mixture loses more than 0.01 AUC to
ridge when c=0 at n=50. It only shows whether the quantity can be estimated in a clean setting, nothing about tissue.

The whitened variant was added after the first run triggered the kill rule, so it is exploratory: it divides each
axis by its standard deviation, estimated in practice from unlabelled tiles, so chance correlation is no longer
concentrated on high-variance axes.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

D, R, N_TEST = 768, 16, 2000
RHOS = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 0.99])
ALPHAS = np.logspace(-4, 4, 17)
SHARES = [0.0, 0.25, 0.5, 0.75, 1.0]
SIZES = [20, 50, 100, 200]


def fit_all(X, y, halves):
    Xc = X - X.mean(0)
    yc = y - y.mean()
    n = len(y)
    out = []
    for H in halves:
        Z = H(Xc)
        K = Z @ Z.T
        scale = max(np.median(np.diag(K)), 1e-9)
        vals, vecs = np.linalg.eigh(K)
        vals = np.clip(vals, 0, None) / scale
        p = vecs.T @ yc
        best, a = -np.inf, 1.0
        for alpha in ALPHAS:
            d = 1 + alpha * vals
            ev = -0.5 * n * np.log((p ** 2 / d).sum() / n + 1e-12) - 0.5 * np.log(d).sum()
            if ev > best:
                best, a = ev, alpha
        theta = Z.T @ (vecs @ (p / (1 + a * vals))) * a / scale
        out.append((best, H(theta[None, :], back=True)[0]))
    return out


def make_half(U, rho, d):
    """Square root of rho*C + (1-rho)*I, with C uniform on span(U) at trace d."""
    lam = d / U.shape[1]
    inside = np.sqrt(rho * lam + (1 - rho))
    outside = np.sqrt(1 - rho)

    def apply(A, back=False):
        P = A @ U
        return (inside - outside) * (P @ U.T) + outside * A

    return apply


def run(placement, signal, reps, rng, whiten=False):
    rows = []
    sx = (np.arange(1, D + 1) ** -1.0)
    sx = np.sqrt(sx / sx.sum() * D)
    for rep in range(reps):
        if placement == "high_variance":
            axes = rng.choice(64, R, replace=False)
        else:
            axes = rng.choice(D, R, replace=False)
        U = np.zeros((D, R))
        U[axes, np.arange(R)] = 1.0
        halves = [make_half(U, r, D) for r in RHOS]
        for c in SHARES:
            a = rng.normal(size=R)
            a /= np.linalg.norm(a)
            v = rng.normal(size=D)
            v[axes] = 0
            v /= np.linalg.norm(v)
            w = np.sqrt(c) * (U @ a) + np.sqrt(1 - c) * v
            for n in SIZES:
                X = rng.normal(size=(n + N_TEST, D)) * sx
                logits = X @ w
                logits = logits / (logits.std() + 1e-9) * signal
                y = (rng.random(n + N_TEST) < 1 / (1 + np.exp(-logits))).astype(float)
                if whiten:
                    X = X / np.sqrt(sx ** 2 + 0.01)
                tr, te = np.arange(n), np.arange(n, n + N_TEST)
                if len(np.unique(y[tr])) < 2:
                    continue
                fits = fit_all(X[tr], y[tr] * 2 - 1, halves)
                ev = np.array([f[0] for f in fits])
                post = np.exp(ev - ev.max())
                post /= post.sum()
                scores = np.array([X[te] @ f[1] for f in fits])
                scores = (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-9)
                auc = [roc_auc_score(y[te], s) for s in scores]
                rows.append(dict(space="whitened" if whiten else "raw", placement=placement, signal=signal, rep=rep, c=c, n=n, e_rho=float(post @ RHOS), ridge=auc[0], fixed90=auc[4], bma=roc_auc_score(y[te], post @ scores), oracle=max(auc), bayes=roc_auc_score(y[te], X[te] @ w)))
    return rows


def main():
    import pandas as pd

    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_columns", 30)
    rng = np.random.default_rng(20261103)
    rows = []
    for whiten in (False, True):
        for placement in ("random", "high_variance"):
            for signal in (0.75, 1.5):
                rows += run(placement, signal, 30, rng, whiten)
                print("done", whiten, placement, signal, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv("idea-stage/sim_trust.tsv", sep="\t", index=False)
    g = r.groupby(["space", "placement", "signal", "n"])
    print("Spearman between E[rho] and true share c")
    print(g.apply(lambda x: spearmanr(x.e_rho, x.c).statistic).unstack("n").round(2).to_string())
    print("\nAUC by true share at n=50, mean over repeats")
    t = r[r.n == 50].groupby(["space", "placement", "signal", "c"])[["e_rho", "ridge", "fixed90", "bma", "oracle", "bayes"]].mean().round(3)
    print(t.to_string())
    print("\nBMA minus ridge, and fixed rho=0.9 minus ridge, when c=0 (no useful prior)")
    z = r[r.c == 0].assign(bma_gain=lambda x: x.bma - x.ridge, fixed_gain=lambda x: x.fixed90 - x.ridge).groupby(["space", "placement", "signal", "n"])[["bma_gain", "fixed_gain"]].mean().round(3)
    print(z.to_string())
    print("\nBMA minus ridge when c=1 (prior fully right)")
    z = r[r.c == 1].assign(bma_gain=lambda x: x.bma - x.ridge).groupby(["space", "placement", "signal", "n"]).bma_gain.mean().unstack("n").round(3)
    print(z.to_string())


if __name__ == "__main__":
    main()
