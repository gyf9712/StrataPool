#!/usr/bin/env python
"""METHOD_BENCHMARK_PROTOCOL.md: E_if3 + evidence ridge against frozen-feature MIL (ABMIL, CLAM-SB, TransMIL, STAMP transformer)
and slide-level FMs (Prov-GigaPath slide encoder, TITAN).

cache ENC COHORT     fixed tile set (at most 4096 per patient, same tiles for every FM), tile file and capped block means. CPU.
blocks512 COHORT     CONCH v1.5 block means on the 512 px grid (the TITAN input), SR386 black tiles dropped. CPU.
slide NAME COHORT    gigapath or titan slide embeddings, patient means. GPU.
plan                 the saved draw plan (at least five per class, inner 80/20 split). No result.
readout [shuffle]    ridge arms: capped and native E_uni/E_if3, slide FMs, 512 px CONCH v1.5. CPU.
work                 claim-based MIL worker over (FM, setting, method) units; --shuffle for the dry run. GPU.
smoke                timing, memory and training-part AUC only; no test AUC printed. GPU.
report               P1 with max-T simultaneous intervals, then P2, then descriptive tables.
Outputs hold summaries only; tile features, models and scores stay on HPC.
"""
import argparse
import copy
import hashlib
import os
import pickle
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_stats as bs
import cell_vs_embedding as cv
import compartment_features as cf
import compartment_selection as sel
import external_compartments as ec
import fm_benchmark as fb
import fm_extract as fx
import head_quality as hq
import partition_pilot as pp

ROOT = fb.ROOT
ENCS = hq.ENCS
CAP = 4096
MB = os.path.join(ROOT, "results/method_bench")
TILES = os.path.join(fb.FM_DIR, "tiles")
CAPD = os.path.join(fb.FM_DIR, "cap")
SLIDE = os.path.join(fb.FM_DIR, "slide")
LOCKS = os.path.join(MB, "locks")
METHODS = ("ABMIL", "CLAM_SB", "TransMIL", "STAMP")
SETTINGS = ("tcga", "sr386", "tcga_to_sr386")
SIZES, MIL_SIZES, REPS, MIN_CLASS = (50, 100, 200), (50, 100), 10, 5
SEED = fb.SEED + 21
STALE = 40 * 60
B = 2000
GRID512, COORD512 = "hest_physical_512", "coords/hest_512px/patches"


def md5int(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 2 ** 32


# ---------- fixed tile set ----------

def cache(enc, cohort):
    os.makedirs(TILES, exist_ok=True)
    os.makedirs(CAPD, exist_ok=True)
    head = fb.head_of(enc)
    gm = hq.group_map(head)
    t = fx.slides(cohort)
    pids = [hq.pid_of(cohort, k) for k in t.slide_key]
    assert len(set(pids)) == len(pids), "one slide per patient expected in TCGA and SR386"
    rows = {}
    for r, pid in zip(t.itertuples(), pids):
        x, xy, _ = hq.read(enc, r.slide_key)
        g = gm[cf.classify(x, head)]
        a, b, _ = cf.interface(xy, g == 0, (g == 1) | (g == 2))
        rng = np.random.default_rng(md5int(pid))
        s = rng.choice(len(x), min(CAP, len(x)), replace=False)
        s = s[np.lexsort((xy[s, 0], xy[s, 1]))]
        xs, gs = x[s], g[s]
        comp = np.stack([cf.mean_of(xs, gs == i) for i in range(len(cf.BLOCKS))])
        iface = np.stack([cf.mean_of(xs, a[s]), cf.mean_of(xs, b[s])])
        rows[pid] = dict(x=xs.astype(np.float16), g=gs.astype(np.int8), a=a[s], b=b[s], all=xs.mean(0), comp=comp, iface=iface, n=len(x))
    names = sorted(rows)
    off = np.r_[0, np.cumsum([len(rows[p]["x"]) for p in names])]
    np.save(os.path.join(TILES, f"{enc}_{cohort}.npy"), np.concatenate([rows[p]["x"] for p in names]))
    np.savez(os.path.join(TILES, f"{enc}_{cohort}_index.npz"), names=np.array(names), off=off, g=np.concatenate([rows[p]["g"] for p in names]),
             a=np.concatenate([rows[p]["a"] for p in names]), b=np.concatenate([rows[p]["b"] for p in names]), ntiles=np.array([rows[p]["n"] for p in names]))
    np.savez(os.path.join(CAPD, f"{enc}_{cohort}.npz"), names=np.array(names), **{k: np.array([rows[p][k] for p in names], np.float32) for k in ("all", "comp", "iface")})
    capped = np.diff(off)
    print(f"{enc} {cohort}: patients {len(names)}, tiles kept median {int(np.median(capped))}, share of patients capped {float((capped == CAP).mean()):.3f}, "
          f"capped block missing share {dict(zip(cf.BLOCKS, np.isnan(np.array([rows[p]['comp'][:, 0] for p in names])).mean(0).round(3).tolist()))}", flush=True)


def load_cap(enc, cohort):
    z = np.load(os.path.join(CAPD, f"{enc}_{cohort}.npz"), allow_pickle=True)
    C = dict(comp=z["comp"], iface=z["iface"], null=np.full_like(z["comp"], np.nan))
    return [str(n) for n in z["names"]], z["all"].astype(np.float64), C


# ---------- 512 px grid (TITAN input) ----------

def read512(key):
    with h5py.File(os.path.join(ec.ee.OWN, "features", GRID512, "conch_v15", f"{key}.h5"), "r") as f:
        x = np.squeeze(f["features"][:]).astype(np.float32)
    with h5py.File(os.path.join(ec.ee.OWN, COORD512, f"{key}_patches.h5"), "r") as f:
        xy, lv0 = f["coords"][:].astype(np.int64), int(f["coords"].attrs["patch_size_level0"])
    assert len(x) == len(xy), key
    p = os.path.join(ec.ee.OWN, "black", f"{key}.npy")
    if os.path.exists(p):
        # A 512 px tile is dropped when the mean unscanned black share of the 256 px tiles whose corners fall inside it reaches ec.BLACK.
        frac = np.load(p)
        with h5py.File(os.path.join(ec.COORD, f"{key}_patches.h5"), "r") as f:
            xy256 = f["coords"][:].astype(np.int64)
        assert len(frac) == len(xy256), key
        ox, oy = xy[:, 0].min() % lv0, xy[:, 1].min() % lv0
        cell = {(int((u - ox) // lv0), int((v - oy) // lv0)): i for i, (u, v) in enumerate(xy)}
        tot, cnt = np.zeros(len(x)), np.zeros(len(x))
        for (u, v), fr in zip(xy256, frac):
            i = cell.get((int((u - ox) // lv0), int((v - oy) // lv0)))
            if i is not None:
                tot[i] += fr
                cnt[i] += 1
        keep = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0) < ec.BLACK
        x, xy = x[keep], xy[keep]
    return x, xy, lv0


def blocks512(cohort):
    head = fb.head_of("conch_v15")
    classes = [str(c) for c in head["classes"]]
    rng = np.random.default_rng(cf.SEED)
    parts = {}
    for r in fx.slides(cohort).itertuples():
        x, xy, _ = read512(r.slide_key)
        # CPTAC: every slide is kept here; the readout takes the patients common to all FMs.
        parts.setdefault(hq.pid_of(cohort, r.slide_key), []).append(cf.slide(x, xy.astype(np.float64), head, classes, rng))
    names, out = [], []
    for pid in sorted(parts):
        names.append(pid)
        out.append(ec.pool(parts[pid]))
    block = np.array([o["block_tiles"] for o in out])
    print(f"conch_v15 512 px {cohort}: patients {len(names)}, block missing share {dict(zip(cf.BLOCKS, (block < cf.MIN_TILES).mean(0).round(3).tolist()))}", flush=True)
    np.savez(fb.path("conch_v15_512", cohort), names=np.array(names), counts=np.array([o["counts"] for o in out]), block_tiles=block,
             iface_tiles=np.array([o["iface_tiles"] for o in out]), **{k: np.array([o[k] for o in out], np.float32) for k in ec.KEYS})


# ---------- slide-level FMs ----------

def slide(name, cohort):
    import torch
    os.makedirs(SLIDE, exist_ok=True)
    dev = "cuda"
    if name == "gigapath":
        import gigapath.slide_encoder as se
        from huggingface_hub import hf_hub_download
        # The hf_hub: form forces a fresh download; the cached checkpoint is passed as a local path instead (same weights).
        model = se.create_model(hf_hub_download("prov-gigapath/prov-gigapath", "slide_encoder.pth"), "gigapath_slide_enc12l768d", 1536).to(dev).eval()
    else:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(fx.TITAN, trust_remote_code=True).to(dev).eval()
    parts = {}
    for r in fx.slides(cohort).itertuples():
        if name == "gigapath":
            x, xy, lv0 = hq.read("gigapath", r.slide_key)
            c20 = xy * 256.0 / lv0
            step = np.median(np.diff(np.unique(np.round(c20[:, 0]))))
            with torch.autocast("cuda", dtype=torch.float16), torch.inference_mode():
                emb = model(torch.from_numpy(x)[None].to(dev), torch.from_numpy(c20)[None].float().to(dev), all_layer_embed=True)[-1]
        else:
            x, xy, lv0 = read512(r.slide_key)
            step = np.median(np.diff(np.unique(xy[:, 0]))) * 512.0 / lv0
            with torch.autocast("cuda", dtype=torch.float16), torch.inference_mode():
                emb = model.encode_slide_from_patch_features(torch.from_numpy(x)[None].to(dev), torch.from_numpy(xy)[None].to(dev), lv0)
        e = emb.float().cpu().numpy().reshape(-1)
        assert e.shape == (768,) and np.isfinite(e).all(), (name, r.slide_key[:30])
        parts.setdefault(hq.pid_of(cohort, r.slide_key), []).append(e)
        if len(parts) % 100 == 1:
            print(name, cohort, len(parts), "patients; median grid step at 20x", step, flush=True)
    names = sorted(parts)
    np.savez(os.path.join(SLIDE, f"{name}_{cohort}.npz"), names=np.array(names), X=np.array([np.mean(parts[p], 0) for p in names], np.float32))
    print(name, cohort, "saved", len(names), "patients", flush=True)


def load_slide(name, cohort):
    z = np.load(os.path.join(SLIDE, f"{name}_{cohort}.npz"), allow_pickle=True)
    return [str(n) for n in z["names"]], z["X"].astype(np.float64)


# ---------- plan ----------

def names_of(cohort):
    """TCGA and SR386: every FM has the same patients. CPTAC: each FM keeps slides by its own tumour tiles, so the intersection."""
    sets = [[str(n) for n in fb.load(e, cohort)[0].index] for e in ENCS]
    if cohort != "cptac":
        assert all(x == sets[0] for x in sets), cohort
        return sets[0]
    return sorted(set.intersection(*map(set, sets)))


def sites_of(cohort, names):
    return np.array([{"tcga": lambda n: n[11:13], "cptac": lambda n: n[7:9], "sr386": lambda n: "SR386"}[cohort](n) for n in names])


def setup(cohort):
    meta, _, _ = fb.load(fb.ANCHOR, cohort)
    Y = fb.tasks(meta.index)
    return meta, Y, fb.make_folds(cohort, meta, Y)


def plan_path(setting):
    return os.path.join(MB, f"plan_{setting}.pkl")


def make_plans(_):
    os.makedirs(MB, exist_ok=True)
    ys = {}
    for i, c in enumerate(("tcga", "sr386", "cptac")):
        if c == "cptac":
            ys[c] = fb.tasks(pd.Index(names_of(c), name="patient_id"))
            continue
        meta, Y, folds = setup(c)
        ys[c] = Y
        if c == "cptac":
            continue
        p = plan_path(c)
        assert not os.path.exists(p), f"{p} exists; the plan is written once"
        plan = bs.make_plan(Y, folds, SIZES, REPS, SEED + i, min_class=MIN_CLASS, inner=True)
        with open(p, "wb") as f:
            pickle.dump(plan, f)
        summary(c, plan)
    for j, x in enumerate(("sr386", "cptac")):
        p = plan_path(f"tcga_to_{x}")
        assert not os.path.exists(p)
        plan = bs.transfer_plan(ys["tcga"], ys[x], SIZES, REPS, SEED + 10 + j, min_class=MIN_CLASS, inner=True)
        with open(p, "wb") as f:
            pickle.dump(plan, f)
        summary(f"tcga_to_{x}", plan)


def summary(name, plan):
    d = pd.DataFrame([dict(task=x["task"], n=x["n"], ok=x["idx"] is not None, tries=x.get("tries", 1)) for x in plan])
    print(f"\nplan {name}: draws by task and n (usable / all)\n" + d.groupby(["task", "n"]).ok.agg(["sum", "size"]).unstack("n").to_string(), flush=True)


def load_plan(setting):
    with open(plan_path(setting), "rb") as f:
        return pickle.load(f)


# ---------- ridge arms ----------

def readout_arms(cohort):
    """{arm: (E, C or None)} aligned with fb.load(ANCHOR, cohort) patients; C None means a plain embedding kernel."""
    names = names_of(cohort)

    def pick(meta_or_names, E, C):
        nm = [str(n) for n in (meta_or_names.index if isinstance(meta_or_names, (pd.DataFrame, pd.Series)) else meta_or_names)]
        pos = {n: i for i, n in enumerate(nm)}
        i = np.array([pos[n] for n in names])
        return E[i], (None if C is None else {k: v[i] for k, v in C.items()})

    arms = {}
    for e in ENCS:
        meta_e, E, C = fb.load(e, cohort)
        E, C = pick(meta_e, E, C)
        arms[f"{e}|E_uni"], arms[f"{e}|E_if3"] = (E, None), (E, C)
        if cohort != "cptac":
            n_c, Ec, Cc = load_cap(e, cohort)
            assert n_c == names, (e, cohort)
            arms[f"{e}|E_uni_cap"], arms[f"{e}|E_if3_cap"] = (Ec, None), (Ec, Cc)
    meta5, E5, C5 = fb.load("conch_v15_512", cohort)
    E5, C5 = pick(meta5, E5, C5)
    arms["conch_v15_512|E_uni"], arms["conch_v15_512|E_if3"] = (E5, None), (E5, C5)
    for s in ("gigapath", "titan"):
        n_s, X = load_slide(s, cohort)
        X, _ = pick(n_s, X, None)
        arms[f"S_{s}"] = (X, None)
    return arms


def kernel(E, C, train, if3):
    if not if3:
        Z = cv.scale_block(E, train)
        return Z @ Z.T
    base, _ = sel.kernels(E, C, train)
    return sum(base[b] for b in pp.IF3)


def join(a, b):
    (Et, Ct), (Ex, Cx) = a, b
    return np.r_[Et, Ex], (None if Ct is None else {k: np.concatenate([Ct[k], Cx[k]]) for k in ("comp", "null", "iface")})


def readout(shuffle=None):
    out_dir = os.path.join(MB, "shuffle" if shuffle else "scores")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED + 99) if shuffle else None
    arms_of = {c: readout_arms(c) for c in ("tcga", "sr386", "cptac")}
    for setting in ("tcga", "sr386", "tcga_to_sr386", "tcga_to_cptac"):
        plan = [d for d in load_plan(setting) if d["idx"] is not None and (not shuffle or (d["n"] == 100 and d["rep"] < 3))]
        if "_to_" in setting:
            x = setting.split("_to_")[1]
            Yt = setup("tcga")[1]
            arms = {a: join(arms_of["tcga"][a], arms_of[x][a]) for a in arms_of[x] if a in arms_of["tcga"]}
            n_t = len(Yt)
            train = np.r_[np.ones(n_t, bool), np.zeros(len(arms_of[x][next(iter(arms_of[x]))][0]), bool)]
            K = {a: kernel(E, C, train, C is not None) for a, (E, C) in arms.items()}
            scores = {}
            for d in plan:
                y = Yt[d["task"]].values[d["idx"]]
                y = rng.permutation(y) if shuffle else y
                for a, M in K.items():
                    scores[(a, 0, d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"] + n_t, y * 2 - 1)[1]
        else:
            meta, Y, folds = setup(setting)
            arms, scores, cur = arms_of[setting], {}, None
            for d in plan:
                if cur != d["fold"]:
                    train = folds != d["fold"]
                    K = {a: kernel(E, C, train, C is not None) for a, (E, C) in arms.items()}
                    cur = d["fold"]
                y = Y[d["task"]].values[d["idx"]]
                y = rng.permutation(y) if shuffle else y
                for a, M in K.items():
                    scores[(a, d["fold"], d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"], y * 2 - 1)[1]
        with open(os.path.join(out_dir, f"readout_{setting}.pkl"), "wb") as f:
            pickle.dump(scores, f)
        print(setting, "readout scores saved", len(scores), flush=True)
        if shuffle:
            shuffled_summary(setting, scores, plan)


def shuffled_summary(setting, scores, plan):
    c = setting.split("_to_")[-1]
    names = names_of(c)
    Y_x, sites = fb.tasks(pd.Index(names, name="patient_id")), sites_of(c, names)
    te_of = {(d["fold"], d["task"]): d["te"] for d in plan}
    acc = {}
    for (a, f, t, n, r), s in scores.items():
        if s is None:
            continue
        te = te_of[(f, t)]
        acc.setdefault(a, []).append(bs.site_centred_auc(Y_x[t].values[te], s, sites[te]))
    print(f"{setting}: shuffled training labels, n=100, three repeats, site-centred test AUC", {a: round(float(np.mean(v)), 4) for a, v in acc.items()}, flush=True)


# ---------- MIL ----------

class Bags:
    def __init__(self, enc, cohort, dev):
        import torch
        z = np.load(os.path.join(TILES, f"{enc}_{cohort}_index.npz"), allow_pickle=True)
        self.names, self.off = [str(n) for n in z["names"]], z["off"]
        assert self.names == names_of(cohort), (enc, cohort)
        self.X = torch.from_numpy(np.load(os.path.join(TILES, f"{enc}_{cohort}.npy"))).to(dev)

    def __getitem__(self, i):
        return self.X[self.off[i]:self.off[i + 1]].float()


def train_predict(method, bags_tr, ids, y, val, bags_te, te, seed, dev):
    """Inner 80/20 split, official epochs and early stopping, best validation checkpoint, scores for te."""
    import torch
    import mil_models as mm
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = bags_tr.X.shape[1]
    tr, va = ids[~val], ids[val]
    ytr, yva = y[~val], y[val]
    ratio = torch.tensor(float((ytr == 0).sum() / max((ytr == 1).sum(), 1)), device=dev)
    model = dict(ABMIL=mm.ABMIL, CLAM_SB=mm.CLAMSB, TransMIL=mm.TransMIL, STAMP=mm.STAMPViT)[method](d).to(dev)
    if method in ("ABMIL", "CLAM_SB"):
        opt, sched = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-5), None
        max_ep, patience, stop_ep, crit = 200, 20, 50, "loss"
    elif method == "TransMIL":
        opt, sched = mm.Lookahead(torch.optim.RAdam(model.parameters(), lr=2e-4, weight_decay=1e-5)), None
        max_ep, patience, stop_ep, crit = 200, 10, 0, "loss"
    else:
        bs_ = min(64, len(tr))
        steps = int(np.ceil(len(tr) / bs_))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=32 * steps, pct_start=.25, div_factor=25, final_div_factor=1e5, anneal_strategy="cos")
        max_ep, patience, stop_ep, crit = 32, 16, 0, "auc"
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev)

    def evaluate(bags, which, yy=None):
        model.eval()
        s, losses = [], []
        with torch.no_grad():
            for j, i in enumerate(which):
                sc, extra = model(bags[i])
                s.append(float(sc))
                if yy is not None:
                    losses.append(float(model.loss(sc, extra, torch.tensor(float(yy[j]), device=dev), ratio)))
        return np.array(s), (float(np.mean(losses)) if losses else None)

    best, best_state, best_ep, wait, ep = None, None, 0, 0, 0
    for ep in range(1, max_ep + 1):
        model.train()
        if method == "STAMP":
            order = rng.permutation(len(tr))
            for k in range(0, len(tr), bs_):
                chunk = order[k:k + bs_]
                xb = torch.stack([bags_tr[tr[j]][torch.from_numpy(rng.choice(len(bags_tr[tr[j]]), 512, replace=len(bags_tr[tr[j]]) < 512)).to(dev)] for j in chunk])
                sc, extra = model(xb)
                loss = model.loss(sc, extra, yt[chunk], ratio)
                if not torch.isfinite(loss):
                    return None, dict(failed=1, epoch=ep)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        else:
            for j in rng.permutation(len(tr)):
                sc, extra = model(bags_tr[tr[j]], label=int(ytr[j]))
                loss = model.loss(sc, extra, yt[j], ratio)
                if not torch.isfinite(loss):
                    return None, dict(failed=1, epoch=ep)
                opt.zero_grad()
                loss.backward()
                opt.step()
        sv, lv = evaluate(bags_tr, va, yva)
        value = -lv if crit == "loss" else roc_auc_score(yva, sv)
        if best is None or value > best:
            best, best_ep, wait = value, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience and ep > stop_ep:
                break
    model.load_state_dict(best_state)
    s_te, _ = evaluate(bags_te, te)
    s_tr, _ = evaluate(bags_tr, tr)
    return s_te, dict(failed=0, best_epoch=best_ep, epochs=ep, train_auc=float(roc_auc_score(ytr, s_tr)))


def mil_shuffle_summary(_):
    """Check 4: site-centred test AUC of the MIL dry run with shuffled training labels, plus failures and epochs."""
    for unit in units(True):
        e, setting, m = unit
        recs = {}
        p = out_path(unit, True)
        if os.path.exists(p):
            with open(p, "rb") as f:
                while True:
                    try:
                        r = pickle.load(f)
                    except (EOFError, pickle.UnpicklingError):
                        break
                    recs[r["key"]] = r
        draws = draws_of(setting, True)
        scores = {(m, f, t, n, rep): (recs[(f, t, n, rep)]["s"] if (f, t, n, rep) in recs else None) for (f, t, n, rep) in [(d["fold"], d["task"], d["n"], d["rep"]) for d in draws]}
        failed = sum(1 for r in recs.values() if r.get("failed"))
        ep = [r["best_epoch"] for r in recs.values() if not r.get("failed")]
        print(unit, f"records {len(recs)} of {len(draws)}, failed {failed}, median best epoch {np.median(ep) if ep else None}", flush=True)
        shuffled_summary(setting, scores, draws)


def units(shuffle):
    if shuffle:
        return [(fb.ANCHOR, s, m) for s in ("tcga", "sr386") for m in METHODS]
    return [(e, s, m) for e in ENCS for s in SETTINGS for m in METHODS]


def out_path(unit, shuffle):
    e, s, m = unit
    return os.path.join(MB, "shuffle" if shuffle else "scores", "mil", f"{s}__{e}__{m}.pkl")


def done_keys(p):
    keys = set()
    if os.path.exists(p):
        with open(p, "rb") as f:
            while True:
                try:
                    keys.add(pickle.load(f)["key"])
                except (EOFError, pickle.UnpicklingError):
                    break
    return keys


def draws_of(setting, shuffle):
    plan = [d for d in load_plan(setting) if d["idx"] is not None and d["n"] in MIL_SIZES]
    return [d for d in plan if d["n"] == 100 and d["rep"] < 3] if shuffle else plan


def work(a):
    import torch
    dev = "cuda"
    start = time.time()
    tag = os.environ.get("LSB_JOBID", "local") + "_" + os.environ.get("LSB_JOBINDEX", "0")
    print("GPU", torch.cuda.get_device_name(0), "tag", tag, flush=True)
    order = np.random.default_rng(md5int(tag)).permutation(len(units(a.shuffle)))
    cache_b = {}
    labels = {c: setup(c)[1] for c in ("tcga", "sr386")}
    while True:
        todo = [units(a.shuffle)[i] for i in order]
        took = False
        left = 0
        for unit in todo:
            e, setting, m = unit
            p = out_path(unit, a.shuffle)
            draws = draws_of(setting, a.shuffle)
            have = done_keys(p)
            rest = [d for d in draws if (d["fold"], d["task"], d["n"], d["rep"]) not in have]
            if not rest:
                continue
            left += 1
            lock = os.path.join(LOCKS, ("shuf__" if a.shuffle else "") + os.path.basename(p) + ".lock")
            os.makedirs(LOCKS, exist_ok=True)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if not fx.claim(lock):
                continue
            took = True
            try:
                src, dst = ("tcga", setting.split("_to_")[1]) if "_to_" in setting else (setting, setting)
                for c in {src, dst}:
                    if (e, c) not in cache_b:
                        cache_b = {k: v for k, v in cache_b.items() if k[0] == e}
                        torch.cuda.empty_cache()
                        cache_b[(e, c)] = Bags(e, c, dev)
                Ytr = labels[src]
                srng = np.random.default_rng(SEED + 77)
                for d in rest:
                    if (time.time() - start) / 60 > a.max_minutes:
                        print("time limit, stopping cleanly", flush=True)
                        sys.exit(3)
                    y = Ytr[d["task"]].values[d["idx"]].astype(int)
                    if a.shuffle:
                        y = srng.permutation(y)
                    t0 = time.time()
                    seed = SEED + md5int(f"{d['fold']}|{d['task']}|{d['n']}|{d['rep']}")
                    s, info = train_predict(m, cache_b[(e, src)], d["idx"], y, d["val"], cache_b[(e, dst)], d["te"], seed % 2 ** 31, dev)
                    rec = dict(key=(d["fold"], d["task"], d["n"], d["rep"]), s=s, seconds=round(time.time() - t0, 1), **info)
                    with open(p, "ab") as f:
                        pickle.dump(rec, f)
                    os.utime(lock)
                print(unit, "complete", flush=True)
            finally:
                fx.release(lock)
        if left == 0:
            print("all units complete", flush=True)
            sys.exit(0)
        if not took:
            if a.short:
                print("nothing free", flush=True)
                sys.exit(0)
            time.sleep(120)


def smoke(a):
    """Timing, memory, epochs and training-part AUC; no test AUC is printed."""
    import torch
    dev = "cuda"
    labels = setup("sr386")[1]
    plan = [d for d in load_plan("sr386") if d["idx"] is not None and d["n"] == 100]
    msi = [d for d in plan if d["task"] == "MSI_or_dMMR"][:3]
    rows = []
    for e in ENCS:
        bags = Bags(e, "sr386", dev)
        for m in METHODS:
            for d in (msi if e == fb.ANCHOR else msi[:2]):
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                y = labels[d["task"]].values[d["idx"]].astype(int)
                s, info = train_predict(m, bags, d["idx"], y, d["val"], bags, d["te"], 1, dev)
                rows.append(dict(fm=e, method=m, seconds=round(time.time() - t0, 1), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                 **{k: v for k, v in info.items()}))
                print(rows[-1], flush=True)
        del bags
        torch.cuda.empty_cache()
    r = pd.DataFrame(rows)
    print("\nsmoke summary (training-part AUC only)\n" + r.groupby(["method", "fm"])[["seconds", "gpu_gb", "best_epoch", "epochs", "train_auc"]].mean().round(2).to_string(), flush=True)


# ---------- report ----------

def mil_scores(setting):
    out = {}
    for e in ENCS:
        for m in METHODS:
            p = out_path((e, setting, m), False)
            if not os.path.exists(p):
                continue
            with open(p, "rb") as f:
                while True:
                    try:
                        r = pickle.load(f)
                    except (EOFError, pickle.UnpicklingError):
                        break
                    out[(f"{e}|{m}", *r["key"])] = r["s"]
    return out


def crossed_for(setting, arms, ns):
    with open(os.path.join(MB, "scores", f"readout_{setting}.pkl"), "rb") as f:
        sc = pickle.load(f)
    sc.update(mil_scores(setting) if setting in SETTINGS else {})
    plan = [d for d in load_plan(setting) if d["idx"] is not None]
    te_of = {(d["fold"], d["task"]): d["te"] for d in plan}
    c = setting.split("_to_")[-1]
    names = names_of(c)
    Y, sites = fb.tasks(pd.Index(names, name="patient_id")), sites_of(c, names)
    if setting in SETTINGS:
        expected = {(d["fold"], d["task"], d["n"], d["rep"]) for d in plan if d["n"] in MIL_SIZES}
        for a in arms:
            if a.split("|")[-1] in METHODS:
                got = {k[1:] for k in sc if k[0] == a}
                assert expected <= got, f"{setting} {a}: {len(expected - got)} MIL draws missing"
    return bs.Crossed(sc, lambda f, t: (te_of[(f, t)], Y[t].values[te_of[(f, t)]]), sites, arms, ns), sc


def cell_verdict(iv, pt):
    lo, hi = zip(*iv)
    if all(l > 0 for l in lo) and all(p >= .01 for p in pt):
        return "E_if3 better"
    if all(l > -.01 for l in lo):
        return "not worse"
    if all(h < 0 for h in hi) and all(p <= -.01 for p in pt):
        return "method better"
    return "uncertain"


def report(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 500)
    mil_arms = [f"{e}|{m}" for e in ENCS for m in METHODS]
    ridge_arms = [f"{e}|{k}" for e in ENCS for k in ("E_uni_cap", "E_if3_cap", "E_uni", "E_if3")] + ["conch_v15_512|E_uni", "conch_v15_512|E_if3", "S_gigapath", "S_titan"]
    point, boot = {}, {}
    for c in ("tcga", "sr386"):
        cr, sc = crossed_for(c, mil_arms + ridge_arms, MIL_SIZES)
        point[c], boot[c] = cr.estimate(), cr.replicates(B, SEED + 31 + (c == "sr386"))
        tab = pd.Series(point[c]).unstack(1)
        print(f"\n===== {c}: task-balanced site-centred AUC (columns n)\n" + tab.round(4).to_string(), flush=True)
    # P1
    p1_point, p1_boot = {}, [{} for _ in range(B)]
    for m in METHODS:
        for c in ("tcga", "sr386"):
            for n in MIL_SIZES:
                f = lambda est: float(np.mean([est[(f"{e}|E_if3_cap", n)] - est[(f"{e}|{m}", n)] for e in ENCS]))
                p1_point[(m, c, n)] = f(point[c])
                for b in range(B):
                    p1_boot[b][(m, c, n)] = f(boot[c][b])
    iv, cval = bs.max_t(p1_point, p1_boot)
    rows, per_method = [], {}
    for m in METHODS:
        ks = [(m, c, n) for c in ("tcga", "sr386") for n in MIL_SIZES]
        per_method[m] = cell_verdict([iv[k] for k in ks], [p1_point[k] for k in ks])
        rows += [dict(method=m, cohort=c, n=n, D=round(p1_point[(m, c, n)], 4), simultaneous_95=tuple(round(v, 4) for v in iv[(m, c, n)])) for (_, c, n) in ks]
    print(f"\nP1: E_if3 (fixed tile set) minus each MIL, mean over 5 FMs; max-T c = {cval:.3f}\n" + pd.DataFrame(rows).to_string(index=False))
    overall = "E_if3 not worse than these locked frozen-feature MIL recipes" if all(v in ("E_if3 better", "not worse") for v in per_method.values()) else \
        ("some MIL better: " + ", ".join(k for k, v in per_method.items() if v == "method better")) if any(v == "method better" for v in per_method.values()) else "uncertain"
    print("P1 per method:", per_method, "\nP1 OVERALL:", overall, flush=True)
    # P2
    pairs = {"gigapath": ("S_gigapath", "gigapath|E_if3"), "titan": ("S_titan", "conch_v15_512|E_if3")}
    p2_point, p2_boot = {}, [{} for _ in range(B)]
    for s, (sa, ea) in pairs.items():
        for c in ("tcga", "sr386"):
            for n in MIL_SIZES:
                p2_point[(s, c, n)] = point[c][(ea, n)] - point[c][(sa, n)]
                for b in range(B):
                    p2_boot[b][(s, c, n)] = boot[c][b][(ea, n)] - boot[c][b][(sa, n)]
    iv2, c2 = bs.max_t(p2_point, p2_boot)
    rows = [dict(slide_fm=s, cohort=c, n=n, D=round(p2_point[(s, c, n)], 4), simultaneous_95=tuple(round(v, 4) for v in iv2[(s, c, n)])) for (s, c, n) in p2_point]
    p2v = {s: cell_verdict([iv2[(s, c, n)] for c in ("tcga", "sr386") for n in MIL_SIZES], [p2_point[(s, c, n)] for c in ("tcga", "sr386") for n in MIL_SIZES]) for s in pairs}
    print(f"\nP2 (paired E_if3 minus slide FM; max-T c = {c2:.3f}); confirmatory only if P1 passed: {overall.startswith('E_if3 not worse')}\n" + pd.DataFrame(rows).to_string(index=False))
    print("P2 per slide FM:", p2v, flush=True)
    # descriptive
    print("\nFM x method cells, E_if3_cap minus method (point estimates)")
    cells = {(e, m, c, n): point[c][(f"{e}|E_if3_cap", n)] - point[c][(f"{e}|{m}", n)] for e in ENCS for m in METHODS for c in ("tcga", "sr386") for n in MIL_SIZES}
    print(pd.Series(cells).unstack([2, 3]).round(4).to_string())
    print("\nMIL minus E_uni_cap (point estimates)")
    print(pd.Series({(e, m, c, n): point[c][(f"{e}|{m}", n)] - point[c][(f"{e}|E_uni_cap", n)] for e in ENCS for m in METHODS for c in ("tcga", "sr386") for n in MIL_SIZES}).unstack([2, 3]).round(4).to_string())
    for setting in ("tcga_to_sr386", "tcga_to_cptac"):
        arms = ridge_arms + (mil_arms if setting == "tcga_to_sr386" else [])
        arms = [a for a in arms if not (setting == "tcga_to_cptac" and a.endswith("_cap"))]
        cr, _ = crossed_for(setting, arms, SIZES)
        print(f"\n===== {setting}: task-balanced AUC (columns n)\n" + pd.Series(cr.estimate()).unstack(1).round(4).to_string(), flush=True)
    for c in ("tcga", "sr386"):
        cr, _ = crossed_for(c, ridge_arms, (200,))
        print(f"\n{c} n=200 ridge arms\n" + pd.Series(cr.estimate()).unstack(1).round(4).to_string(), flush=True)
    stats = []
    for s in SETTINGS:
        for e in ENCS:
            for m in METHODS:
                p = out_path((e, s, m), False)
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        recs = []
                        while True:
                            try:
                                recs.append(pickle.load(f))
                            except (EOFError, pickle.UnpicklingError):
                                break
                    r = pd.DataFrame(recs)
                    stats.append(dict(setting=s, fm=e, method=m, draws=len(r), failed=int(r.failed.sum()), best_epoch_median=r.best_epoch.median() if "best_epoch" in r else np.nan,
                                      epochs_median=r.epochs.median() if "epochs" in r else np.nan, seconds_median=r.seconds.median()))
    print("\nMIL runs\n" + pd.DataFrame(stats).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--short", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=2700)
    a = ap.parse_args()
    if a.mode == "cache":
        cache(*a.args)
    elif a.mode == "blocks512":
        blocks512(a.args[0])
    elif a.mode == "slide":
        slide(*a.args)
    elif a.mode == "plan":
        make_plans(None)
    elif a.mode == "readout":
        readout(shuffle=a.shuffle)
    elif a.mode == "work":
        work(a)
    elif a.mode == "smoke":
        smoke(a)
    elif a.mode == "milshuffle":
        mil_shuffle_summary(None)
    elif a.mode == "report":
        report(None)


if __name__ == "__main__":
    main()
