#!/usr/bin/env python
"""Analyses requested by the external review, round 1 (review-stage/AUTO_REVIEW.md, 2026-11-12). All post hoc and descriptive.

readout   extra ridge arms on the saved method-benchmark draw plan (same draws, same model): E_comp, E_null, E_if, and two
          missing-block sensitivities of E_if3 (blocks with < 20 tiles treated as missing; E_if3 plus a block-presence kernel).
          Saves results/method_bench/scores/review_r1_{setting}.pkl. CPU.
report    from the saved scores (no refitting):
          1  E_if3 - E_uni per FM, cohort and n with the paired crossed bootstrap and max-T (replaces the FM-benchmark TCGA intervals)
          2  mechanism: E_comp - E_null, E_if3 - E_comp, E_if3 - E_if
          3  missing-block sensitivity and missing shares per cohort
          4  TCGA metric sensitivity: pooled, site-centred, site-stratified AUC
          5  per-task effects
          6  TITAN: one-sided bounds and the smallest supported non-inferiority margin
          7  Monte Carlo standard error over the 10 repeats
Summaries only; scores stay on HPC.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb  # noqa: E402

bs, fb, sel, pp, cv, ev, cf = mb.bs, mb.fb, mb.sel, mb.pp, mb.cv, mb.fb.ev, mb.cf
ENCS, METHODS = mb.ENCS, mb.METHODS
NEW = ("E_comp", "E_null", "E_if", "E_if3_t20", "E_if3_ind")
SEED = mb.SEED + 700
B = 2000
SETTINGS = ("tcga", "sr386", "tcga_to_sr386", "tcga_to_cptac")


# ---------- readout ----------

def native(enc, cohort, names):
    """fb.load arrays plus tile counts, aligned to names."""
    z = np.load(fb.path(enc, cohort), allow_pickle=True)
    pos = {str(n): i for i, n in enumerate(z["names"])}
    i = np.array([pos[n] for n in names])
    C = {k: z[k].astype(np.float32)[i] for k in ("comp", "null", "iface")}
    return z["all"].astype(np.float64)[i], C, z["block_tiles"][i], z["iface_tiles"][i]


def arm_data(cohort):
    names = mb.names_of(cohort)
    out = {}
    for e in ENCS:
        E, C, bt, it = native(e, cohort, names)
        C20 = {k: v.copy() for k, v in C.items()}
        C20["comp"][bt < 20] = np.nan
        C20["iface"][it < 20] = np.nan
        ind = np.c_[bt[:, [0, 1, 3]] >= cf.MIN_TILES, it >= cf.MIN_TILES].astype(np.float64)
        out[e] = dict(E=E, C=C, C20=C20, ind=ind)
    return out


def join(a, b):
    return {k: (np.r_[a[k], b[k]] if not isinstance(a[k], dict) else {j: np.concatenate([a[k][j], b[k][j]]) for j in a[k]}) for k in a}


def kernels(d, train):
    base, lib = sel.kernels(d["E"], d["C"], train)
    if3 = sum(base[b] for b in pp.IF3)
    base20, _ = sel.kernels(d["E"], d["C20"], train)
    Zi = d["ind"] - d["ind"][train].mean(0)
    Zi = Zi / (d["ind"][train].std(0).mean() + 1e-9)
    return {"E_comp": lib["E_comp"], "E_null": ev.null_kernel(d["C"], train), "E_if": lib["E_if"],
            "E_if3_t20": sum(base20[b] for b in pp.IF3), "E_if3_ind": if3 + Zi @ Zi.T}


def readout(_):
    data = {c: arm_data(c) for c in ("tcga", "sr386", "cptac")}
    for setting in SETTINGS:
        plan = [d for d in mb.load_plan(setting) if d["idx"] is not None]
        scores = {}
        if "_to_" in setting:
            x = setting.split("_to_")[1]
            Yt = mb.setup("tcga")[1]
            n_t = len(Yt)
            train = np.r_[np.ones(n_t, bool), np.zeros(len(data[x][ENCS[0]]["E"]), bool)]
            K = {f"{e}|{a}": M for e in ENCS for a, M in kernels(join(data["tcga"][e], data[x][e]), train).items()}
            for d in plan:
                y = Yt[d["task"]].values[d["idx"]]
                for a, M in K.items():
                    scores[(a, 0, d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"] + n_t, y * 2 - 1)[1]
        else:
            _, Y, folds = mb.setup(setting)
            cur = None
            for d in plan:
                if cur != d["fold"]:
                    train = folds != d["fold"]
                    K = {f"{e}|{a}": M for e in ENCS for a, M in kernels(data[setting][e], train).items()}
                    cur = d["fold"]
                y = Y[d["task"]].values[d["idx"]]
                for a, M in K.items():
                    scores[(a, d["fold"], d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"], y * 2 - 1)[1]
        with open(os.path.join(mb.MB, "scores", f"review_r1_{setting}.pkl"), "wb") as f:
            pickle.dump(scores, f)
        print(setting, "scores saved", len(scores), flush=True)


# ---------- report helpers ----------

def all_scores(setting, mil=False):
    sc = {}
    for name in (f"readout_{setting}.pkl", f"review_r1_{setting}.pkl"):
        with open(os.path.join(mb.MB, "scores", name), "rb") as f:
            sc.update(pickle.load(f))
    if mil and setting in mb.SETTINGS:
        sc.update(mb.mil_scores(setting))
    return sc


def context(setting):
    plan = [d for d in mb.load_plan(setting) if d["idx"] is not None]
    te_of = {(d["fold"], d["task"]): d["te"] for d in plan}
    c = setting.split("_to_")[-1]
    names = mb.names_of(c)
    Y, sites = fb.tasks(pd.Index(names, name="patient_id")), mb.sites_of(c, names)
    return te_of, Y, sites


def crossed(setting, sc, arms, ns, centre=True, tasks=None):
    te_of, Y, sites = context(setting)
    if tasks is not None:
        sc = {k: v for k, v in sc.items() if k[2] in tasks}
    lab_of = lambda f, t: (te_of[(f, t)], Y[t].values[te_of[(f, t)]])
    if centre:
        return bs.Crossed(sc, lab_of, sites, arms, ns)
    orig = bs.cs.centred
    bs.cs.centred = lambda s, g: np.asarray(s, float)
    try:
        return bs.Crossed(sc, lab_of, sites, arms, ns)
    finally:
        bs.cs.centred = orig


def point_metric(setting, sc, arms, ns, fn):
    """Task-balanced value with an arbitrary per-draw metric fn(lab, score, sites); same averaging as bs.Crossed.estimate."""
    te_of, Y, sites = context(setting)
    acc = {}
    for (a, f, t, n, rep), s in sc.items():
        if a in arms and n in ns and s is not None:
            te = te_of[(f, t)]
            acc.setdefault((a, n, t, f), []).append(fn(Y[t].values[te], np.asarray(s, float), sites[te]))
    per_ft = {k: np.nanmean(v) for k, v in acc.items()}
    per_t = {}
    for (a, n, t, f), v in per_ft.items():
        per_t.setdefault((a, n, t), []).append(v)
    out = {}
    for (a, n, t), v in per_t.items():
        out.setdefault((a, n), []).append(np.nanmean(v))
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def contrast(est, pairs, ns, avg=None):
    """pairs: {label: (arm_a, arm_b)} or, with avg, {label: [(a, b), ...]} averaged."""
    out = {}
    for lab, p in pairs.items():
        for n in ns:
            ps = p if isinstance(p, list) else [p]
            out[(lab, n)] = float(np.mean([est[(a, n)] - est[(b, n)] for a, b in ps]))
    return out


def boot_table(points, boots, title, family_note):
    """points[(label, cohort, n)], boots list of same keys. max-T over all keys."""
    iv, c = bs.max_t(points, boots)
    rows = [dict(contrast=k[0], cohort=k[1], n=k[2], D=round(points[k], 4), simultaneous_95=tuple(round(x, 4) for x in iv[k]),
                 lower_gt_0=iv[k][0] > 0) for k in points]
    print(f"\n{title}; max-T over {len(points)} contrasts ({family_note}), c = {c:.3f}\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    return iv


def unadj(points, boots, level=.95):
    keys = list(points)
    D = np.array([[b[k] for k in keys] for b in boots])
    lo, hi = np.nanpercentile(D, [(1 - level) / 2 * 100, (1 + level) / 2 * 100], axis=0)
    return {k: (lo[i], hi[i]) for i, k in enumerate(keys)}


def mcse(cr, pairs, ns):
    """SD over repeats of the per-repeat task-balanced contrast, divided by sqrt(R)."""
    reps = sorted({r for v in cr.cells.values() for r in v})
    vals = {}
    for r in reps:
        est = cr.estimate(picks={k: [r] for k in cr.cells})
        for k, v in contrast(est, pairs, ns).items():
            vals.setdefault(k, []).append(v)
    return {k: float(np.std(v, ddof=1) / np.sqrt(len(v))) for k, v in vals.items()}


# ---------- report ----------

def report(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 1000)
    within = ("tcga", "sr386")
    ns3 = (50, 100, 200)
    ridge = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_if3", "E_uni_cap", "E_if3_cap") + NEW] + ["conch_v15_512|E_if3", "S_titan"]
    mil = [f"{e}|{m}" for e in ENCS for m in METHODS]
    point, boot, crs, scs = {}, {}, {}, {}
    for i, c in enumerate(within):
        scs[c] = all_scores(c, mil=True)
        crs[c] = crossed(c, scs[c], ridge + mil, ns3)
        point[c], boot[c] = crs[c].estimate(), crs[c].replicates(B, SEED + i)

    def fam(pairs, ns, cohorts=within):
        pt = {(lab, c, n): v for c in cohorts for (lab, n), v in contrast(point[c], pairs, ns).items()}
        bt = [{(lab, c, n): v for c in cohorts for (lab, n), v in contrast(boot[c][b], pairs, ns).items()} for b in range(B)]
        return pt, bt

    # 1. Q6 recomputed
    p1 = {e: (f"{e}|E_if3", f"{e}|E_uni") for e in ENCS}
    pt, bt = fam(p1, ns3)
    iv1 = boot_table(pt, bt, "1. E_if3 - E_uni (all tiles, core tasks, 10 repeats)", "5 FMs x 2 cohorts x n 50/100/200")
    ms = {c: mcse(crs[c], p1, ns3) for c in within}
    print("Monte Carlo SE over repeats (E_if3 - E_uni):\n" + pd.Series({(lab, c, n): round(v, 4) for c in within for (lab, n), v in ms[c].items()}).unstack([1, 2]).to_string(), flush=True)

    # 2. mechanism
    pairs2 = {f"{e}:{k}": v for e in ENCS for k, v in (("comp-null", (f"{e}|E_comp", f"{e}|E_null")), ("if3-comp", (f"{e}|E_if3", f"{e}|E_comp")),
                                                         ("if3-if", (f"{e}|E_if3", f"{e}|E_if")), ("null-uni", (f"{e}|E_null", f"{e}|E_uni")))}
    pairs2.update({f"mean5:{k}": [(f"{e}|{a}", f"{e}|{b}") for e in ENCS] for k, (a, b) in (("comp-null", ("E_comp", "E_null")), ("if3-comp", ("E_if3", "E_comp")),
                                                                                         ("if3-if", ("E_if3", "E_if")), ("null-uni", ("E_null", "E_uni")))})
    pt, bt = fam(pairs2, (50, 100))
    boot_table(pt, bt, "2. Mechanism contrasts", "per FM and 5-FM mean x 4 contrasts x 2 cohorts x n 50/100")

    # 3. missing blocks
    pairs3 = {f"{e}:{k}": (f"{e}|{a}", f"{e}|E_if3") for e in ENCS for k, a in (("t20-t10", "E_if3_t20"), ("ind-plain", "E_if3_ind"))}
    pairs3.update({f"mean5:{k}": [(f"{e}|{a}", f"{e}|E_if3") for e in ENCS] for k, a in (("t20-t10", "E_if3_t20"), ("ind-plain", "E_if3_ind"))})
    pt, bt = fam(pairs3, (50, 100))
    boot_table(pt, bt, "3. Missing-block sensitivity of E_if3", "per FM and mean x 2 variants x 2 cohorts x n 50/100")
    rows = []
    for c in ("tcga", "sr386", "cptac"):
        names = mb.names_of(c)
        for e in ENCS:
            _, _, bt_, it_ = native(e, c, names)
            r = dict(cohort=c, fm=e)
            r.update({f"miss10_{b}": round(float((bt_[:, j] < 10).mean()), 3) for j, b in enumerate(cf.BLOCKS)})
            r.update({"miss10_if_t": round(float((it_[:, 0] < 10).mean()), 3), "miss10_if_h": round(float((it_[:, 1] < 10).mean()), 3)})
            r.update({f"miss20_{b}": round(float((bt_[:, j] < 20).mean()), 3) for j, b in enumerate(cf.BLOCKS) if b != "immune"})
            r["tumour_share_median"] = round(float(np.median(bt_[:, 0] / np.maximum(bt_.sum(1), 1))), 3)
            rows.append(r)
    print("\nMissing-block shares (fraction of patients with < 10 or < 20 tiles in the block)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)

    # 4. TCGA metric sensitivity
    pairs4 = {**{f"{e}:if3-uni": (f"{e}|E_if3", f"{e}|E_uni") for e in ENCS},
              **{f"mean5:if3cap-{m}": [(f"{e}|E_if3_cap", f"{e}|{m}") for e in ENCS] for m in METHODS},
              "if3_512-titan": ("conch_v15_512|E_if3", "S_titan")}
    arms4 = sorted({a for p in pairs4.values() for x in (p if isinstance(p, list) else [p]) for a in x})
    sc = scs["tcga"]
    pooled_pt = point_metric("tcga", sc, arms4, (50, 100), lambda y, s, g: roc_auc_score(y, s))
    strat_pt = point_metric("tcga", sc, arms4, (50, 100), bs.site_stratified_auc)
    cent_pt = {k: point["tcga"][k] for k in pooled_pt}
    tab = pd.DataFrame({m: contrast(est, pairs4, (50, 100)) for m, est in (("pooled", pooled_pt), ("site_centred", cent_pt), ("site_stratified", strat_pt))})
    print("\n4. TCGA metric sensitivity, contrast point estimates\n" + tab.round(4).to_string(), flush=True)
    absol = pd.DataFrame({m: est for m, est in (("pooled", pooled_pt), ("site_centred", cent_pt), ("site_stratified", strat_pt))})
    print("absolute task-balanced AUC by metric\n" + absol.round(4).to_string(), flush=True)
    crp = crossed("tcga", sc, arms4, (50, 100), centre=False)
    pp_, pb = crp.estimate(), crp.replicates(B, SEED + 9)
    ptp = {(lab, "tcga_pooled", n): v for (lab, n), v in contrast(pp_, pairs4, (50, 100)).items()}
    btp = [{(lab, "tcga_pooled", n): v for (lab, n), v in contrast(b, pairs4, (50, 100)).items()} for b in pb]
    boot_table(ptp, btp, "4b. TCGA pooled AUC (no site centring), crossed bootstrap", "contrasts above x n 50/100")

    # 5. per-task effects
    rows = []
    for k, setting in enumerate(SETTINGS):
        s_all = scs.get(setting) or all_scores(setting, mil=setting == "tcga_to_sr386")
        te_of, Y, _ = context(setting)
        tasks = sorted({t for (_, t) in te_of})
        arms5 = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_if3")] + ([f"{e}|{a}" for e in ENCS for a in ("E_if3_cap", "ABMIL")] if setting in mb.SETTINGS else [])
        pr5 = {"if3-uni": [(f"{e}|E_if3", f"{e}|E_uni") for e in ENCS]}
        if setting in mb.SETTINGS:
            pr5["if3cap-ABMIL"] = [(f"{e}|E_if3_cap", f"{e}|ABMIL") for e in ENCS]
        for j, t in enumerate(tasks):
            cr = crossed(setting, s_all, arms5, (100,), tasks={t})
            est, bb = cr.estimate(), cr.replicates(1000, SEED + 100 + 10 * k + j)
            pt5, bt5 = contrast(est, pr5, (100,)), [contrast(b, pr5, (100,)) for b in bb]
            ci = unadj(pt5, bt5)
            for key, v in pt5.items():
                rows.append(dict(setting=setting, task=t, contrast=key[0], n=100, D=round(v, 4), ci95_unadjusted=tuple(round(x, 4) for x in ci[key])))
    print("\n5. Per-task effects, 5-FM mean, n = 100 (unadjusted 95% crossed-bootstrap intervals)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)

    # 6. TITAN
    pt6, bt6 = fam({"if3_512-titan": ("conch_v15_512|E_if3", "S_titan")}, (50, 100))
    lo1 = {k: float(np.nanpercentile([b[k] for b in bt6], 5)) for k in pt6}
    print("\n6. E_if3(512 px CONCH v1.5) - TITAN: point and one-sided 95% lower bound (unadjusted). Non-inferiority at margin m holds when lower > -m.")
    print(pd.DataFrame([dict(cohort=k[1], n=k[2], D=round(pt6[k], 4), lower_one_sided_95=round(lo1[k], 4), smallest_margin_supported=round(max(0, -lo1[k]), 4)) for k in pt6]).to_string(index=False), flush=True)
    print("smallest margin supported jointly (max over settings):", round(max(max(0, -v) for v in lo1.values()), 4))

    # 7. MCSE for P1 and P2 headline contrasts
    pr7 = {**{f"mean5:if3cap-{m}": [(f"{e}|E_if3_cap", f"{e}|{m}") for e in ENCS] for m in METHODS}, "if3_512-titan": ("conch_v15_512|E_if3", "S_titan")}
    ms7 = {c: mcse(crs[c], pr7, (50, 100)) for c in within}
    print("\n7. Monte Carlo SE over repeats, method-benchmark headline contrasts\n" + pd.Series({(lab, c, n): round(v, 4) for c in within for (lab, n), v in ms7[c].items()}).unstack([1, 2]).to_string(), flush=True)

    # transfer settings, descriptive
    for setting in ("tcga_to_sr386", "tcga_to_cptac"):
        s_all = all_scores(setting)
        arms = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_if3", "E_comp", "E_null", "E_if3_t20", "E_if3_ind")]
        est = crossed(setting, s_all, arms, ns3).estimate()
        print(f"\n{setting}: task-balanced AUC (columns n)\n" + pd.Series(est).unstack(1).round(4).to_string(), flush=True)


if __name__ == "__main__":
    {"readout": readout, "report": report}[sys.argv[1]](None)
