#!/usr/bin/env python
"""Analyses requested by the external re-review (review-stage/AUTO_REVIEW.md, 2026-11-12, gpt-6.1-sol). All post hoc and descriptive.

tiles COHORT   one pass over the native tiles of every slide, all five FMs (CPU):
               per patient and FM the tissue-head confidence (probability of the assigned group, mean over block tiles), the share
               of block tiles below .5, the five group shares, cross-FM agreement (share of the other four heads giving the same
               group, tiles aligned by grid position), and for TCGA and SR386 ten independent shuffled-partition nulls (N3):
               block labels permuted among the block tiles with seed md5(patient, k), same tiles and block sizes as E_comp.
               The recomputed E_comp block means are checked against the stored ones.
readout        ridge scores on the saved method-benchmark draws (same model, no inner CV):
               E_null_k for k = 0..9 (N3) and E_comp on the capped tile set (N2: same tile budget as MIL), TCGA, SR386, TCGA->SR386;
               twelve extra repeats at n = 50 (new draws, repeats 10..21, saved plan) for the ridge arms in TCGA and SR386 (W10).
report         A  N3  E_comp - E_null over ten shuffles
               B  N2  E_comp against uniform pooling and against the MIL re-implementations (capped tiles)
               C  W11 gain against head confidence, cross-FM agreement and block abundance by cohort and FM; tertiles;
                      fixed exclusion of the 20% of test patients with the lowest head confidence
               D  W10 E_if3 - E_uni and E_comp - E_uni at n = 50 with 22 repeats, MCSE
               E  N4/N5 task sets, label counts, usable draws, MIL fitting and validation counts
Summaries only; tile features, nulls and scores stay on HPC.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import review_r1 as r1  # noqa: E402

mb = r1.mb
bs, fb, sel, pp, cv, ev, cf, hq, fx = mb.bs, mb.fb, mb.sel, mb.pp, mb.cv, mb.fb.ev, mb.cf, mb.hq, mb.fx
ENCS, METHODS = mb.ENCS, mb.METHODS
K_NULL = 10
OUT = os.path.join(fb.ROOT, "results/review_r2")
SEED = mb.SEED + 800
B = 2000
LOW = .2
NULLS = tuple(f"E_null_k{k}" for k in range(K_NULL))


# ---------- tiles ----------

def probs(x, head):
    z = (x - head["mean"]) / head["scale"]
    lg = z @ head["coef"].T + head["intercept"]
    lg -= lg.max(1, keepdims=True)
    p = np.exp(lg)
    return p / p.sum(1, keepdims=True)


def tiles(cohort):
    os.makedirs(OUT, exist_ok=True)
    heads = {e: fb.head_of(e) for e in ENCS}
    gmaps = {e: hq.group_map(heads[e]) for e in ENCS}
    want_null = cohort in ("tcga", "sr386")
    stored = {e: np.load(fb.path(e, cohort), allow_pickle=True) for e in ENCS}
    spos = {e: {str(n): i for i, n in enumerate(stored[e]["names"])} for e in ENCS}
    per, nulls, gap, bad, unaligned = {}, {e: {} for e in ENCS}, {e: 0.0 for e in ENCS}, [], 0
    for j, r in enumerate(fx.slides(cohort).itertuples()):
        pid = hq.pid_of(cohort, r.slide_key)
        X = {}
        try:
            for e in ENCS:
                X[e] = hq.read(e, r.slide_key)[0]
        except (OSError, KeyError, AssertionError) as err:
            bad.append((r.slide_key[:30], repr(err)[:60]))
            continue
        rec, G = {}, {}
        for e in ENCS:
            x = X[e]
            p = probs(x, heads[e])
            g = gmaps[e][p.argmax(1)]
            gp = np.stack([p[:, gmaps[e] == k].sum(1) for k in range(5)], 1)
            conf = gp[np.arange(len(g)), g]
            used = g < 4
            G[e] = g
            rec[e] = dict(n=len(x), used=int(used.sum()), conf=float(conf[used].sum()), low=float((conf[used] < .5).sum()),
                          shares=np.bincount(g, minlength=5).astype(float), tum=int((g == 0).sum()))
            if want_null:
                comp = np.stack([cf.mean_of(x, g == i) for i in range(4)])
                ref = stored[e]["comp"][spos[e][pid]]
                both = np.isfinite(comp) & np.isfinite(ref)
                gap[e] = max(gap[e], float(np.abs(comp[both] - ref[both]).max()) if both.any() else 0.0,
                             float((np.isfinite(comp) != np.isfinite(ref)).any()))
                lab = np.where(used, g, -1)
                nk = np.empty((K_NULL, 4, x.shape[1]), np.float32)
                for k in range(K_NULL):
                    rng = np.random.default_rng(mb.md5int(f"{pid}|null|{k}"))
                    l2 = lab.copy()
                    l2[used] = rng.permutation(lab[used])
                    nk[k] = np.stack([cf.mean_of(x, l2 == i) for i in range(4)])
                nulls[e][pid] = nk
        if len({len(g) for g in G.values()}) == 1:
            Gm = np.stack([G[e] for e in ENCS])
            for i, e in enumerate(ENCS):
                rec[e]["agree"] = float(((np.delete(Gm, i, 0) == Gm[i]).sum(0) / 4).sum())
            rec["all5"], rec["T"] = float((Gm == Gm[0]).all(0).sum()), len(Gm[0])
        else:
            unaligned += 1
        per.setdefault(pid, []).append(rec)
        if j % 100 == 0:
            print(cohort, j, "slides", flush=True)
    names = sorted(per)
    if want_null:
        assert all(len(v) == 1 for v in per.values()), "one slide per patient expected"
    conf, low, agree, shares = (np.full((len(names), 5), np.nan) for _ in range(4))
    shares = np.full((len(names), 5, 5), np.nan)
    all5 = np.full(len(names), np.nan)
    for i, pid in enumerate(names):
        for k, e in enumerate(ENCS):
            # CPTAC: the slides each FM keeps (tumour tiles >= MIN_TILES), as in fm_benchmark.blocks
            rs = [s for s in per[pid] if cohort != "cptac" or s[e]["tum"] >= cf.MIN_TILES]
            if not rs:
                continue
            u = sum(s[e]["used"] for s in rs)
            conf[i, k] = sum(s[e]["conf"] for s in rs) / max(u, 1)
            low[i, k] = sum(s[e]["low"] for s in rs) / max(u, 1)
            sh = sum(s[e]["shares"] for s in rs)
            shares[i, k] = sh / sh.sum()
            ra = [s for s in rs if "T" in s]
            if ra:
                agree[i, k] = sum(s[e]["agree"] for s in ra) / sum(s["T"] for s in ra)
        ra = [s for s in per[pid] if "T" in s]
        if ra:
            all5[i] = sum(s["all5"] for s in ra) / sum(s["T"] for s in ra)
    np.savez(os.path.join(OUT, f"tiles_{cohort}.npz"), names=np.array(names), conf=conf, low=low, agree=agree, all5=all5, shares=shares)
    if want_null:
        for e in ENCS:
            assert [str(n) for n in stored[e]["names"]] == names, (e, cohort)
            np.save(os.path.join(OUT, f"null_{e}_{cohort}.npy"), np.stack([nulls[e][p] for p in names]))
    print(f"{cohort}: patients {len(names)}, unreadable slides {len(bad)} {bad[:3]}, slides without aligned tiles across FMs {unaligned}", flush=True)
    if want_null:
        print("largest |recomputed - stored| E_comp block mean (1.0 would flag a missing-block mismatch):", {e: round(v, 6) for e, v in gap.items()}, flush=True)
    print("median head confidence by FM", dict(zip(ENCS, np.nanmedian(conf, 0).round(3))), "median agreement", dict(zip(ENCS, np.nanmedian(agree, 0).round(3))), flush=True)


def tile_stats(cohort, names):
    z = np.load(os.path.join(OUT, f"tiles_{cohort}.npz"), allow_pickle=True)
    pos = {str(n): i for i, n in enumerate(z["names"])}
    i = np.array([pos[n] for n in names])
    return {k: z[k][i] for k in ("conf", "low", "agree", "all5", "shares")}


# ---------- readout ----------

def null_arrays(enc, cohort, names):
    z = np.load(os.path.join(OUT, f"tiles_{cohort}.npz"), allow_pickle=True)
    pos = {str(n): i for i, n in enumerate(z["names"])}
    N = np.load(os.path.join(OUT, f"null_{enc}_{cohort}.npy"), mmap_mode="r")
    return np.asarray(N[np.array([pos[n] for n in names])], np.float32)


def arm_data(cohort):
    names = mb.names_of(cohort)
    out = {}
    for e in ENCS:
        E, C, _, _ = r1.native(e, cohort, names)
        n_c, Ec, Cc = mb.load_cap(e, cohort)
        assert n_c == names, (e, cohort)
        out[e] = dict(E=E, C=C, Ec=Ec, Cc=Cc, N=null_arrays(e, cohort, names))
    return out


def join(a, b):
    out = {}
    for k in a:
        out[k] = {j: np.concatenate([a[k][j], b[k][j]]) for j in a[k]} if isinstance(a[k], dict) else np.concatenate([a[k], b[k]])
    return out


def kernels(d, train, ext=False):
    if ext:
        base, lib = sel.kernels(d["E"], d["C"], train)
        basec, libc = sel.kernels(d["Ec"], d["Cc"], train)
        return {"E_uni": base["all"], "E_if3": sum(base[b] for b in pp.IF3), "E_comp": lib["E_comp"], "E_null": ev.null_kernel(d["C"], train),
                "E_uni_cap": basec["all"], "E_if3_cap": sum(basec[b] for b in pp.IF3), "E_comp_cap": libc["E_comp"]}
    out = {f"E_null_k{k}": ev.null_kernel(dict(null=d["N"][:, k]), train) for k in range(K_NULL)}
    out["E_comp_cap"] = sel.kernels(d["Ec"], d["Cc"], train)[1]["E_comp"]
    return out


def ext_plan(setting, i):
    p = os.path.join(OUT, f"plan_ext_{setting}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    _, Y, folds = mb.setup(setting)
    plan = bs.make_plan(Y, folds, (50,), 12, SEED + i, min_class=mb.MIN_CLASS, inner=True)
    for d in plan:
        d["rep"] += 10
    base = {(d["fold"], d["task"]): d["te"] for d in mb.load_plan(setting)}
    assert all(np.array_equal(base[(d["fold"], d["task"])], d["te"]) for d in plan), "test sets must match the saved plan"
    with open(p, "wb") as f:
        pickle.dump(plan, f)
    return plan


def score_plan(plan, K_of, Y, offset=0, transfer=False, folds=None):
    scores, cur, K = {}, None, None
    for d in plan:
        if not transfer and cur != d["fold"]:
            K, cur = K_of(folds != d["fold"]), d["fold"]
        y = Y[d["task"]].values[d["idx"]]
        for a, M in K.items():
            scores[(a, 0 if transfer else d["fold"], d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"] + offset, y * 2 - 1)[1]
    return scores


def readout(_):
    data = {c: arm_data(c) for c in ("tcga", "sr386")}
    for i, setting in enumerate(("tcga", "sr386", "tcga_to_sr386")):
        plan = [d for d in mb.load_plan(setting) if d["idx"] is not None]
        if "_to_" in setting:
            Yt = mb.setup("tcga")[1]
            n_t = len(Yt)
            train = np.r_[np.ones(n_t, bool), np.zeros(len(data["sr386"][ENCS[0]]["E"]), bool)]
            K = {f"{e}|{a}": M for e in ENCS for a, M in kernels(join(data["tcga"][e], data["sr386"][e]), train).items()}
            sc = {}
            for d in plan:
                y = Yt[d["task"]].values[d["idx"]]
                for a, M in K.items():
                    sc[(a, 0, d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"] + n_t, y * 2 - 1)[1]
        else:
            _, Y, folds = mb.setup(setting)
            K_of = lambda tr, s=setting: {f"{e}|{a}": M for e in ENCS for a, M in kernels(data[s][e], tr).items()}
            sc = score_plan(plan, K_of, Y, folds=folds)
            ext = [d for d in ext_plan(setting, i) if d["idx"] is not None]
            K_ext = lambda tr, s=setting: {f"{e}|{a}": M for e in ENCS for a, M in kernels(data[s][e], tr, ext=True).items()}
            se = score_plan(ext, K_ext, Y, folds=folds)
            with open(os.path.join(mb.MB, "scores", f"review_r2_ext_{setting}.pkl"), "wb") as f:
                pickle.dump(se, f)
            print(setting, "extra n = 50 repeats: usable draws", len(ext), "scores", len(se), flush=True)
        with open(os.path.join(mb.MB, "scores", f"review_r2_{setting}.pkl"), "wb") as f:
            pickle.dump(sc, f)
        print(setting, "scores saved", len(sc), flush=True)


# ---------- report helpers ----------

def scores_of(setting, mil=False, ext=False):
    sc = r1.all_scores(setting, mil=mil)
    p = os.path.join(mb.MB, "scores", f"review_r2_{setting}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            sc.update(pickle.load(f))
    if ext:
        with open(os.path.join(mb.MB, "scores", f"review_r2_ext_{setting}.pkl"), "rb") as f:
            sc.update(pickle.load(f))
    return sc


def crossed_keep(setting, sc, arms, ns, keep):
    """bs.Crossed with the test patients restricted to keep (boolean over the test cohort); scores are subset to match."""
    te_of, Y, sites = r1.context(setting)
    te2 = {k: te[keep[te]] for k, te in te_of.items()}
    sub = {}
    for k, s in sc.items():
        if k[0] in arms and k[3] in ns:
            te = te_of[(k[1], k[2])]
            sub[k] = None if s is None else np.asarray(s, float)[keep[te]]
    return bs.Crossed(sub, lambda f, t: (te2[(f, t)], Y[t].values[te2[(f, t)]]), sites, arms, ns)


def family(objs, pairs, ns, Bn=B, seed=SEED):
    """objs {label: Crossed}. Returns points and bootstrap replicates keyed (contrast, label, n)."""
    pt, bt = {}, [dict() for _ in range(Bn)]
    for j, (lab, cr) in enumerate(objs.items()):
        est, reps = cr.estimate(), cr.replicates(Bn, seed + j)
        pt.update({(c, lab, n): v for (c, n), v in r1.contrast(est, pairs, ns).items()})
        for b in range(Bn):
            bt[b].update({(c, lab, n): v for (c, n), v in r1.contrast(reps[b], pairs, ns).items()})
    return pt, bt


def per_fm(name, a, b):
    out = {f"{e}:{name}": (f"{e}|{a}", f"{e}|{b}") for e in ENCS}
    out[f"mean5:{name}"] = [(f"{e}|{a}", f"{e}|{b}") for e in ENCS]
    return out


# ---------- report ----------

def report(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 2000)
    within, mil_set = ("tcga", "sr386"), ("tcga", "sr386", "tcga_to_sr386")
    ns2 = (50, 100)
    sc = {s: scores_of(s, mil=s in mb.SETTINGS) for s in r1.SETTINGS}

    # A. N3
    arms = [f"{e}|{a}" for e in ENCS for a in ("E_comp", "E_null") + NULLS]
    objs = {s: r1.crossed(s, sc[s], arms, ns2) for s in mil_set}
    rows = []
    for s, cr in objs.items():
        est = cr.estimate()
        for n in ns2:
            for e in ENCS + ("mean5",):
                fms = ENCS if e == "mean5" else (e,)
                ks = [np.mean([est[(f"{f}|E_comp", n)] - est[(f"{f}|{a}", n)] for f in fms]) for a in NULLS]
                orig = np.mean([est[(f"{f}|E_comp", n)] - est[(f"{f}|E_null", n)] for f in fms])
                rows.append(dict(setting=s, n=n, fm=e, original_shuffle=round(orig, 4), min_10=round(min(ks), 4), median_10=round(float(np.median(ks)), 4),
                                 max_10=round(max(ks), 4), sd_10=round(float(np.std(ks, ddof=1)), 4)))
    print("A. E_comp - E_null_k over ten independent shuffles (point estimates; 'original' is the single fixed shuffle used so far)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    pairsA = {f"{e}:comp-null10": [(f"{e}|E_comp", f"{e}|{a}") for a in NULLS] for e in ENCS}
    pairsA["mean5:comp-null10"] = [(f"{e}|E_comp", f"{e}|{a}") for e in ENCS for a in NULLS]
    pt, bt = family(objs, pairsA, ns2)
    r1.boot_table(pt, bt, "A2. E_comp - mean over ten shuffles of E_null_k, crossed bootstrap", "per FM and 5-FM mean x 3 settings x n 50/100")

    # B. N2
    arms = [f"{e}|{a}" for e in ENCS for a in ("E_comp", "E_uni", "E_if3")]
    objs = {s: r1.crossed(s, sc[s], arms, (50, 100, 200)) for s in r1.SETTINGS}
    pt, bt = family(objs, {**per_fm("comp-uni", "E_comp", "E_uni"), **per_fm("if3-comp", "E_if3", "E_comp")}, (50, 100, 200), seed=SEED + 10)
    r1.boot_table(pt, bt, "B1. E_comp - E_uni and E_if3 - E_comp, native tiles", "per FM and mean x 2 contrasts x 4 settings x n 50/100/200")
    arms = [f"{e}|{a}" for e in ENCS for a in ("E_comp_cap", "E_if3_cap") + METHODS]
    objs = {s: r1.crossed(s, sc[s], arms, ns2) for s in mil_set}
    pairsB = {f"mean5:compcap-{m}": [(f"{e}|E_comp_cap", f"{e}|{m}") for e in ENCS] for m in METHODS}
    pairsB.update({f"{e}:compcap-ABMIL": (f"{e}|E_comp_cap", f"{e}|ABMIL") for e in ENCS})
    pairsB["mean5:if3cap-compcap"] = [(f"{e}|E_if3_cap", f"{e}|E_comp_cap") for e in ENCS]
    pt, bt = family(objs, pairsB, ns2, seed=SEED + 20)
    r1.boot_table(pt, bt, "B2. E_comp on the capped tiles (MIL tile budget) against the MIL re-implementations", "contrasts above x 3 settings x n 50/100")
    for s, cr in objs.items():
        print(f"{s}: task-balanced AUC, capped arms and MIL (columns n)\n" + pd.Series(cr.estimate()).unstack(1).round(4).to_string(), flush=True)

    # C. W11
    cohort_of = {"tcga": "tcga", "sr386": "sr386", "tcga_to_sr386": "sr386", "tcga_to_cptac": "cptac"}
    stats = {c: tile_stats(c, mb.names_of(c)) for c in ("tcga", "sr386", "cptac")}
    rows = []
    for c, st in stats.items():
        for k, e in enumerate(ENCS):
            r = dict(cohort=c, fm=e, conf_median=np.nanmedian(st["conf"][:, k]), low_share_median=np.nanmedian(st["low"][:, k]),
                     agree_median=np.nanmedian(st["agree"][:, k]))
            r.update({f"share_{g}": np.nanmedian(st["shares"][:, k, j]) for j, g in enumerate(hq.GROUPS)})
            rows.append(r)
    desc = pd.DataFrame(rows)
    print("\nC1. Head confidence, cross-FM agreement and group shares (patient medians)\n" + desc.round(3).to_string(index=False), flush=True)
    print("all-five-heads agreement, patient median:", {c: round(float(np.nanmedian(st["all5"])), 3) for c, st in stats.items()}, flush=True)
    arms = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_if3")]
    gains = []
    for s in r1.SETTINGS:
        est = r1.crossed(s, sc[s], arms, ns2).estimate()
        for e in ENCS:
            d = desc[(desc.cohort == cohort_of[s]) & (desc.fm == e)].iloc[0]
            gains.append(dict(setting=s, fm=e, gain_n50=est[(f"{e}|E_if3", 50)] - est[(f"{e}|E_uni", 50)], gain_n100=est[(f"{e}|E_if3", 100)] - est[(f"{e}|E_uni", 100)],
                              conf=d.conf_median, agree=d.agree_median, tumour_share=d.share_tumour, immune_share=d.share_immune, unused_share=d.share_unused))
    g = pd.DataFrame(gains)
    print("\nC2. Gain E_if3 - E_uni per setting and FM next to the test cohort's head statistics\n" + g.round(4).to_string(index=False), flush=True)
    print("Spearman rho over the 20 setting x FM points (not independent; descriptive):",
          {v: round(float(spearmanr(g.gain_n100, g[v])[0]), 3) for v in ("conf", "agree", "tumour_share", "immune_share", "unused_share")}, flush=True)
    rows = []
    pairsC = {"mean5:if3-uni": [(f"{e}|E_if3", f"{e}|E_uni") for e in ENCS]}
    for i, s in enumerate(r1.SETTINGS):
        st = stats[cohort_of[s]]
        q = {"conf": np.nanmean(st["conf"], 1), "agree": np.nanmean(st["agree"], 1), "tumour_share": np.nanmean(st["shares"][:, :, 0], 1)}
        for j, (v, x) in enumerate(q.items()):
            cut = np.nanquantile(x, [1 / 3, 2 / 3])
            for t, keep in enumerate((x <= cut[0], (x > cut[0]) & (x <= cut[1]), x > cut[1])):
                cr = crossed_keep(s, sc[s], arms, (100,), keep)
                est, reps = cr.estimate(), cr.replicates(500, SEED + 100 + 30 * i + 3 * j + t)
                pt_ = r1.contrast(est, pairsC, (100,))
                ci = r1.unadj(pt_, [r1.contrast(b, pairsC, (100,)) for b in reps])
                key = ("mean5:if3-uni", 100)
                rows.append(dict(setting=s, by=v, tertile=("low", "mid", "high")[t], patients=int(keep.sum()), D=round(pt_[key], 4), ci95_unadjusted=tuple(round(x_, 4) for x_ in ci[key])))
    print("\nC3. E_if3 - E_uni (5-FM mean, n = 100) within tertiles of the test patients' head statistics (mean over the five FMs)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    full, excl = {}, {}
    for s in r1.SETTINGS:
        st = stats[cohort_of[s]]
        x = np.nanmean(st["conf"], 1)
        full[s] = r1.crossed(s, sc[s], arms, ns2)
        excl[s] = crossed_keep(s, sc[s], arms, ns2, ~(x < np.nanquantile(x, LOW)))
    pairs = per_fm("if3-uni", "E_if3", "E_uni")
    pt, bt = family({**{f"{s}|all": full[s] for s in full}, **{f"{s}|excl20": excl[s] for s in excl}}, pairs, ns2, seed=SEED + 300)
    r1.boot_table(pt, bt, f"C4. E_if3 - E_uni with all test patients and without the {int(LOW * 100)}% lowest head confidence (fixed rule)", "per FM and mean x 4 settings x 2 test sets x n 50/100")

    # D. W10
    arms = [f"{e}|{a}" for e in ENCS for a in ("E_uni", "E_if3", "E_comp")]
    objs = {s: r1.crossed(s, scores_of(s, ext=True), arms, (50,)) for s in within}
    for s, cr in objs.items():
        reps = sorted({r for v in cr.cells.values() for r in v})
        print(f"\nD. {s}: repeats at n = 50 now {len(reps)} ({reps[0]}..{reps[-1]})", flush=True)
    pairsD = {**per_fm("if3-uni", "E_if3", "E_uni"), **per_fm("comp-uni", "E_comp", "E_uni")}
    pt, bt = family(objs, pairsD, (50,), seed=SEED + 400)
    r1.boot_table(pt, bt, "D1. n = 50 with 22 repeats", "per FM and mean x 2 contrasts x 2 cohorts")
    print("D2. Monte Carlo SE over 22 repeats\n" + pd.Series({(lab, s, n): round(v, 4) for s, cr in objs.items() for (lab, n), v in r1.mcse(cr, pairsD, (50,)).items()}).unstack([1]).to_string(), flush=True)

    # E. N4 / N5
    for s in r1.SETTINGS:
        plan = mb.load_plan(s)
        te_of, Y, _ = r1.context(s)
        rows = []
        for t in sorted({d["task"] for d in plan}):
            ds = [d for d in plan if d["task"] == t]
            r = dict(task=t, cohort_pos=int((Y[t] == 1).sum()), cohort_neg=int((Y[t] == 0).sum()), test_folds=len({d["fold"] for d in ds}))
            for n in mb.SIZES:
                dn = [d for d in ds if d["n"] == n]
                ok = [d for d in dn if d["idx"] is not None]
                r[f"usable_n{n}"] = f"{len(ok)}/{len(dn)}"
                if ok and "val" in ok[0] and n in mb.MIL_SIZES:
                    r[f"mil_fit_n{n}"] = int(np.median([n - d["val"].sum() for d in ok]))
            rows.append(r)
        print(f"\nE. {s}: tasks, labels in the test cohort, usable draws (min {mb.MIN_CLASS} per class), MIL fitting patients after the inner validation split\n" + pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    {"tiles": lambda: tiles(sys.argv[2]), "readout": lambda: readout(None), "report": lambda: report(None)}[sys.argv[1]]()
