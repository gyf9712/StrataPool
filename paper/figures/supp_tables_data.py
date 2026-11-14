#!/usr/bin/env python
"""Task-level results and TCGA metric sensitivity for the supplement (compute node only). Reads saved scores; summaries only.

A. Task level, 5-encoder mean, n = 50 and 100, primary analysis (10 repeats), one task at a time:
   stratified readout (main, with interface strata) minus mean pooling, all tiles: TCGA, SR386, TCGA -> SR386, TCGA -> CPTAC;
   stratified readout minus ABMIL, fixed tile set: TCGA, SR386, TCGA -> SR386.
   Unadjusted 95% crossed-bootstrap intervals (1,000 replicates per task); positives / negatives and eligible test folds.
B. TCGA metric sensitivity, 5-encoder mean, n = 50 and 100, six contrasts:
   pooled AUC after within-site score centring (primary) and plain pooled AUC, each with simultaneous 95% intervals
   (max-T over the 12 contrasts of that metric, 2,000 replicates); site-stratified AUC (same-site pairs only), point estimates.
Writes results/figures/supp_tables/{task_level.csv, metric_sens.csv} and Markdown rows to stdout.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402

bs, ENCS, METHODS = mb.bs, mb.ENCS, mb.METHODS
NS = (50, 100)
SEED = mb.SEED + 1500
OUT = os.path.join(mb.ROOT, "results/figures/supp_tables")
TASK_NAME = {"MSI_or_dMMR": "MSI / dMMR", "BRAF_V600E": "BRAF V600E", "KRAS_hotspot": "KRAS hotspot", "PIK3CA_any": "PIK3CA mutation",
             "right_sided": "Right-sided tumour", "node_positive": "Nodal metastasis", "m_status": "Distant metastasis"}
ORDER = list(TASK_NAME)
SET_NAME = {"tcga": "TCGA", "sr386": "SR386", "tcga_to_sr386": "TCGA → SR386", "tcga_to_cptac": "TCGA → CPTAC"}


def f3(v, sign=True):
    if v is None or not np.isfinite(v):
        return "—"
    s = f"{abs(v):.3f}"[1:] if abs(v) < 1 else f"{abs(v):.3f}"
    if not sign:
        return s
    return ("−" if round(v, 3) < 0 else "+") + s


def fci(v, lo, hi):
    return f"{f3(v)} [{f3(lo)}, {f3(hi)}]"


def mean5(a, b):
    return [(f"{e}|{a}", f"{e}|{b}") for e in ENCS]


def task_level():
    rows = []
    for k, setting in enumerate(r1.SETTINGS):
        has_mil = setting in mb.SETTINGS
        sc = r1.all_scores(setting, mil=has_mil)
        te_of, Y, _ = r1.context(setting)
        tasks = sorted({t for (_, t) in te_of}, key=lambda t: ORDER.index(t) if t in ORDER else 99)
        arms = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_if3")]
        pairs = {"strat-mean": mean5("E_if3", "E_uni")}
        if has_mil:
            arms += [f"{e}|{a}" for e in ENCS for a in ("E_if3_cap", "ABMIL")]
            pairs["stratcap-ABMIL"] = mean5("E_if3_cap", "ABMIL")
        for j, t in enumerate(tasks):
            y = Y[t].values
            folds = sorted({f for (f, tt) in te_of if tt == t})
            te_all = np.unique(np.concatenate([te_of[(f, t)] for f in folds]))
            cr = r1.crossed(setting, sc, arms, NS, tasks={t})
            est, bb = cr.estimate(), cr.replicates(1000, SEED + 100 * k + j)
            pt, bt = r1.contrast(est, pairs, NS), [r1.contrast(b, pairs, NS) for b in bb]
            ci = r1.unadj(pt, bt)
            for n in NS:
                r = dict(setting=setting, task=t, n=n, pos_cohort=int(np.nansum(y == 1)), neg_cohort=int(np.nansum(y == 0)),
                         pos_test=int((y[te_all] == 1).sum()), neg_test=int((y[te_all] == 0).sum()), eligible_folds=len(folds),
                         auc_mean=float(np.mean([est[(f"{e}|E_uni", n)] for e in ENCS])),
                         auc_strat=float(np.mean([est[(f"{e}|E_if3", n)] for e in ENCS])))
                for lab in pairs:
                    r[f"{lab}"], (r[f"{lab}_lo"], r[f"{lab}_hi"]) = pt[(lab, n)], ci[(lab, n)]
                if has_mil:
                    r["auc_stratcap"] = float(np.mean([est[(f"{e}|E_if3_cap", n)] for e in ENCS]))
                    r["auc_abmil"] = float(np.mean([est[(f"{e}|ABMIL", n)] for e in ENCS]))
                rows.append(r)
            print(setting, t, "done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "task_level.csv"), index=False, float_format="%.5f")
    print("\n### A1. Stratified minus mean pooling, all tiles (Markdown rows)\n")
    print("| Setting | Task | Positives / negatives (test) | Eligible test folds | Mean pooling AUC, n = 50 / 100 | Stratified − mean pooling, n = 50 | Stratified − mean pooling, n = 100 |")
    print("|---|---|---|---|---|---|---|")
    for (s, task), g in t.groupby(["setting", "task"], sort=False):
        a, b = g[g.n == 50].iloc[0], g[g.n == 100].iloc[0]
        print(f"| {SET_NAME[s]} | {TASK_NAME.get(task, task)} | {a.pos_test} / {a.neg_test} | {a.eligible_folds} | {f3(a.auc_mean, False)} / {f3(b.auc_mean, False)} | "
              f"{fci(a['strat-mean'], a['strat-mean_lo'], a['strat-mean_hi'])} | {fci(b['strat-mean'], b['strat-mean_lo'], b['strat-mean_hi'])} |")
    print("\n### A2. Stratified minus ABMIL, fixed tile set (Markdown rows)\n")
    print("| Setting | Task | ABMIL AUC, n = 50 / 100 | Stratified − ABMIL, n = 50 | Stratified − ABMIL, n = 100 |")
    print("|---|---|---|---|---|")
    for (s, task), g in t[t.setting.isin(mb.SETTINGS)].groupby(["setting", "task"], sort=False):
        a, b = g[g.n == 50].iloc[0], g[g.n == 100].iloc[0]
        print(f"| {SET_NAME[s]} | {TASK_NAME.get(task, task)} | {f3(a.auc_abmil, False)} / {f3(b.auc_abmil, False)} | "
              f"{fci(a['stratcap-ABMIL'], a['stratcap-ABMIL_lo'], a['stratcap-ABMIL_hi'])} | {fci(b['stratcap-ABMIL'], b['stratcap-ABMIL_lo'], b['stratcap-ABMIL_hi'])} |")
    pos = t.groupby(["setting", "n"]).apply(lambda g: f"{int((g['strat-mean'] > 0).sum())}/{len(g)}")
    print("\ntasks with a positive point estimate (stratified − mean pooling):\n" + pos.to_string(), flush=True)
    print("cohort-level counts check (pos_cohort/neg_cohort):\n" + t[t.n == 50][["setting", "task", "pos_cohort", "neg_cohort", "pos_test", "neg_test", "eligible_folds"]].to_string(index=False), flush=True)


def metric_sens():
    sc = r1.all_scores("tcga", mil=True)
    pairs = {"Stratified − mean pooling (all tiles)": mean5("E_if3", "E_uni"),
             "Stratified − mean pooling (fixed tile set)": mean5("E_if3_cap", "E_uni_cap")}
    pairs.update({f"Stratified − {m} (fixed tile set)": mean5("E_if3_cap", m) for m in METHODS})
    arms = sorted({a for p in pairs.values() for x in p for a in x})
    out = {}
    for name, centre, seed in (("centred", True, SEED + 900), ("pooled", False, SEED + 901)):
        cr = r1.crossed("tcga", sc, arms, NS, centre=centre)
        est, bb = cr.estimate(), cr.replicates(2000, seed)
        pt = {(lab, "tcga", n): v for (lab, n), v in r1.contrast(est, pairs, NS).items()}
        bt = [{(lab, "tcga", n): v for (lab, n), v in r1.contrast(b, pairs, NS).items()} for b in bb]
        iv, c = bs.max_t(pt, bt)
        print(name, "max-T over", len(pt), "contrasts, c =", round(c, 3), flush=True)
        out[name] = {k: (pt[k], *iv[k]) for k in pt}
    strat = r1.contrast(r1.point_metric("tcga", sc, arms, NS, bs.site_stratified_auc), pairs, NS)
    pooled_chk = r1.contrast(r1.point_metric("tcga", sc, arms, NS, lambda y, s, g: roc_auc_score(y, s)), pairs, NS)
    rows = []
    print("\n### B. TCGA metric sensitivity (Markdown rows)\n")
    print("| Contrast (encoder mean) | n | Pooled AUC after within-site score centring (primary) | Plain pooled AUC | Site-stratified AUC |")
    print("|---|---|---|---|---|")
    for lab in pairs:
        for n in NS:
            c_, p_ = out["centred"][(lab, "tcga", n)], out["pooled"][(lab, "tcga", n)]
            rows.append(dict(contrast=lab, n=n, centred=c_[0], centred_lo=c_[1], centred_hi=c_[2], pooled=p_[0], pooled_lo=p_[1], pooled_hi=p_[2],
                             pooled_point_check=pooled_chk[(lab, n)], site_stratified=strat[(lab, n)]))
            print(f"| {lab} | {n} | {fci(*c_)} | {fci(*p_)} | {f3(strat[(lab, n)])} |")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "metric_sens.csv"), index=False, float_format="%.5f")
    print("\n" + t.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 1000)
    metric_sens()
    task_level()
