#!/usr/bin/env python
"""Shared pieces for HEAD_QUALITY_PROTOCOL.md and METHOD_BENCHMARK_PROTOCOL.md: the saved draw plan, the two TCGA metrics,
the paired crossed bootstrap (repeats and patients resampled together) and max-T simultaneous intervals."""
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_site_check as cs

FLOOR = 8


def site_centred_auc(lab, s, sites):
    """Called within-site AUC in earlier documents: scores centred per site, then one pooled AUC."""
    return roc_auc_score(lab, cs.centred(s, sites))


def site_stratified_auc(lab, s, sites):
    """Only positive-negative pairs from the same site, pair-weighted."""
    num = den = 0.0
    for g in np.unique(sites):
        m = sites == g
        p, q = int((lab[m] == 1).sum()), int((lab[m] == 0).sum())
        if p and q:
            num += roc_auc_score(lab[m], s[m]) * p * q
            den += p * q
    return num / den if den else np.nan


def inner_split(y, rng, share=.2):
    """Stratified validation mask over the support draw: round(share * class count), at least one per class."""
    val = np.zeros(len(y), bool)
    for c in (0, 1):
        pos = np.where(y == c)[0]
        k = max(1, int(round(share * len(pos))))
        val[rng.choice(pos, k, replace=False)] = True
    return val


def make_plan(Y, folds, sizes, reps, seed, min_class=0, inner=False):
    """One entry per fold, task, n and repeat. idx is None when min_class could not be met in 1000 tries.
    Test folds need FLOOR positives and negatives, as in every earlier analysis."""
    rng = np.random.default_rng(seed)
    plan = []
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        for t in Y.columns:
            lab = Y[t].values
            pool = np.where(train & ~np.isnan(lab))[0]
            te = test & ~np.isnan(lab)
            if (lab[te] == 1).sum() < FLOOR or (lab[te] == 0).sum() < FLOOR:
                continue
            for n in sizes:
                if len(pool) < n:
                    continue
                for rep in range(reps):
                    idx, tries = None, 0
                    for tries in range(1, (1000 if min_class else 1) + 1):
                        cand = rng.choice(pool, n, replace=False)
                        y = lab[cand]
                        if not min_class or min((y == 1).sum(), (y == 0).sum()) >= min_class:
                            idx = cand
                            break
                    d = dict(fold=int(f), task=t, n=n, rep=rep, idx=idx, te=np.where(te)[0], tries=tries)
                    if inner and idx is not None:
                        d["val"] = inner_split(lab[idx], rng)
                    plan.append(d)
    return plan


def transfer_plan(Y_t, Y_x, sizes, reps, seed, min_class=0, inner=False):
    """Train on TCGA (indices into TCGA), test on every labelled external patient (indices into the external cohort)."""
    rng = np.random.default_rng(seed)
    plan = []
    for t in [c for c in Y_x.columns if c in Y_t.columns]:
        lab = Y_t[t].values
        pool = np.where(~np.isnan(lab))[0]
        te = np.where(~np.isnan(Y_x[t].values))[0]
        for n in sizes:
            for rep in range(reps):
                idx = None
                for _ in range(1000 if min_class else 1):
                    cand = rng.choice(pool, n, replace=False)
                    y = lab[cand]
                    if not min_class or min((y == 1).sum(), (y == 0).sum()) >= min_class:
                        idx = cand
                        break
                d = dict(fold=0, task=t, n=n, rep=rep, idx=idx, te=te)
                if inner and idx is not None:
                    d["val"] = inner_split(lab[idx], rng)
                plan.append(d)
    return plan


def patient_weights(sites, rng):
    """Sites resampled, then patients within each drawn site; a single-site cohort reduces to a patient bootstrap."""
    w = np.zeros(len(sites))
    groups = [np.where(sites == g)[0] for g in np.unique(sites)]
    for k in rng.integers(0, len(groups), len(groups)):
        g = groups[k]
        w[g] += rng.multinomial(len(g), np.ones(len(g)) / len(g))
    return w


class Crossed:
    """Task-balanced AUC per arm and n, point estimate and bootstrap replicates.
    scores[(arm, fold, task, n, rep)] = test scores aligned with the plan's te (None for a failed draw, counted as .5).
    Each replicate redraws the repeats within every fold, task and n, and the patients; all arms share the redraw."""

    def __init__(self, scores, lab_of, sites, arms, ns):
        self.sites, self.arms, self.ns = sites, list(arms), list(ns)
        self.cells = {}
        for (a, f, t, n, rep), s in scores.items():
            if a not in self.arms or n not in self.ns:
                continue
            self.cells.setdefault((f, t, n), {}).setdefault(rep, {})[a] = s
        self.prep = {}
        for (f, t, n), reps in self.cells.items():
            for rep, by_arm in reps.items():
                for a, s in by_arm.items():
                    if s is None:
                        self.prep[(a, f, t, n, rep)] = None
                        continue
                    te, lab = lab_of(f, t)
                    c = cs.centred(np.asarray(s, float), sites[te])
                    o = np.argsort(c, kind="stable")
                    self.prep[(a, f, t, n, rep)] = (te[o], lab[o].astype(float))

    def _auc(self, key, w):
        p = self.prep.get(key)
        if p is None:
            return .5
        te, y = p
        ww = w[te]
        pos, neg = ww * y, ww * (1 - y)
        d = pos.sum() * neg.sum()
        return float((pos * np.cumsum(neg)).sum() / d) if d > 0 else np.nan

    def estimate(self, w=None, picks=None):
        """{(arm, n): task-balanced value}. picks[(f, t, n)] = repeat ids to use (with multiplicity)."""
        w = np.ones(len(self.sites)) if w is None else w
        acc = {}
        for (f, t, n), reps in self.cells.items():
            ids = sorted(reps) if picks is None else picks[(f, t, n)]
            for a in self.arms:
                v = np.nanmean([self._auc((a, f, t, n, r), w) for r in ids])
                acc.setdefault((a, n, t), []).append(v)
        per_task = {k: np.nanmean(v) if np.isfinite(v).any() else np.nan for k, v in acc.items()}
        out = {}
        for (a, n, t), v in per_task.items():
            out.setdefault((a, n), []).append(v)
        # A resample can leave a task's only eligible test fold without one class; that task is skipped in that replicate,
        # as pandas means and np.nanpercentile did in tile_selection.patient_bootstrap. The count is kept for reporting.
        self.dropped = sum(int(np.isnan(v).sum()) for v in map(np.array, out.values()))
        return {k: float(np.nanmean(v)) for k, v in out.items()}

    def replicates(self, B, seed):
        rng = np.random.default_rng(seed)
        reps, dropped = [], 0
        for _ in range(B):
            w = patient_weights(self.sites, rng)
            picks = {k: list(rng.choice(sorted(v), len(v), replace=True)) for k, v in self.cells.items()}
            reps.append(self.estimate(w, picks))
            dropped += self.dropped > 0
        self.dropped_share = dropped / B
        print(f"bootstrap: share of replicates with at least one task skipped {self.dropped_share:.3f}", flush=True)
        return reps


def max_t(point, boot, level=.95):
    """point[j], boot[b][j] for contrasts j. Simultaneous two-sided intervals D_j +- c * s_j."""
    keys = list(point)
    D = np.array([[b[k] for k in keys] for b in boot])
    s = np.nanstd(D, 0, ddof=1)
    Z = np.abs((D - np.array([point[k] for k in keys])) / s)
    c = float(np.nanquantile(np.nanmax(Z, 1), level))
    return {k: (point[k] - c * s[i], point[k] + c * s[i]) for i, k in enumerate(keys)}, c


def selftest():
    rng = np.random.default_rng(0)
    sites = np.array(["a"] * 30 + ["b"] * 30)
    lab = np.r_[np.tile([0, 1], 15), np.tile([0, 1], 15)].astype(float)
    s = lab + rng.normal(0, .1, 60)
    assert abs(site_centred_auc(lab, s, sites) - 1) < 1e-9 and abs(site_stratified_auc(lab, s, sites) - 1) < 1e-9
    te = np.arange(60)
    scores = {(a, 0, "t", 50, r): (s if a == "good" else rng.normal(0, 1, 60)) for a in ("good", "noise") for r in range(10)}
    cr = Crossed(scores, lambda f, t: (te, lab), sites, ("good", "noise"), (50,))
    e = cr.estimate()
    assert abs(e[("good", 50)] - 1) < 1e-9 and abs(e[("noise", 50)] - .5) < .1, e
    boot = cr.replicates(50, 1)
    iv, c = max_t({"d": e[("good", 50)] - e[("noise", 50)]}, [{"d": b[("good", 50)] - b[("noise", 50)]} for b in boot])
    assert iv["d"][0] > 0 and c > 0
    print("bench_stats self test passed", flush=True)


if __name__ == "__main__":
    selftest()
