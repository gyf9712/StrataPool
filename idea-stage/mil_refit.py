#!/usr/bin/env python
"""ABMIL under a matched label budget: the epoch count selected on the inner 80/20 split of the benchmark is reused to refit
ABMIL on all n training patients, so that it uses the same number of labelled patients as the ridge readouts.
Same draws, tiles, architecture, optimiser and seed as method_benchmark; only the fitting set and the stopping rule differ.
Modes: work (GPU; unit chosen by LSB_JOBINDEX, resumable), report (CPU).
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb
import review_r1 as r1

ENCS, NS, B = mb.ENCS, mb.MIL_SIZES, 2000
SEED = mb.SEED + 2500
ARM = "ABMIL_full"
UNITS = [(e, s) for s in mb.SETTINGS for e in ENCS]


def path(e, s):
    return os.path.join(mb.MB, "scores", "mil_refit", f"{s}__{e}__{ARM}.pkl")


def records(p):
    out = {}
    if os.path.exists(p):
        with open(p, "rb") as f:
            while True:
                try:
                    r = pickle.load(f)
                except (EOFError, pickle.UnpicklingError):
                    break
                out[r["key"]] = r
    return out


def refit(bags_tr, ids, y, epochs, bags_te, te, seed, dev):
    import torch
    import mil_models as mm
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = mm.ABMIL(bags_tr.X.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-5)
    ratio = torch.tensor(float((y == 0).sum() / max((y == 1).sum(), 1)), device=dev)
    yt = torch.as_tensor(y, dtype=torch.float32, device=dev)
    for _ in range(epochs):
        model.train()
        for j in rng.permutation(len(ids)):
            sc, extra = model(bags_tr[ids[j]], label=int(y[j]))
            loss = model.loss(sc, extra, yt[j], ratio)
            if not torch.isfinite(loss):
                return None
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return np.array([float(model(bags_te[i])[0]) for i in te])


def work(_):
    import torch
    dev = "cuda"
    start = time.time()
    i = int(os.environ.get("LSB_JOBINDEX", "1")) - 1
    e, setting = UNITS[i]
    print("GPU", torch.cuda.get_device_name(0), "unit", e, setting, flush=True)
    old = records(mb.out_path((e, setting, "ABMIL"), False))
    p = path(e, setting)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    have = records(p)
    src, dst = ("tcga", setting.split("_to_")[1]) if "_to_" in setting else (setting, setting)
    bags = {c: mb.Bags(e, c, dev) for c in {src, dst}}
    Ytr = mb.setup(src)[1]
    todo = [d for d in mb.draws_of(setting, False) if (d["fold"], d["task"], d["n"], d["rep"]) not in have]
    print("draws to do", len(todo), flush=True)
    for d in todo:
        if (time.time() - start) / 60 > 24:
            print("time limit, stopping cleanly", flush=True)
            sys.exit(3)
        key = (d["fold"], d["task"], d["n"], d["rep"])
        o = old.get(key)
        y = Ytr[d["task"]].values[d["idx"]].astype(int)
        if o is None or o.get("failed") or o.get("s") is None:
            rec = dict(key=key, s=None, epochs=0)
        else:
            seed = (mb.SEED + mb.md5int(f"{d['fold']}|{d['task']}|{d['n']}|{d['rep']}")) % 2 ** 31
            t0 = time.time()
            s = refit(bags[src], d["idx"], y, int(o["best_epoch"]), bags[dst], d["te"], seed, dev)
            rec = dict(key=key, s=s, epochs=int(o["best_epoch"]), seconds=round(time.time() - t0, 2))
        with open(p, "ab") as f:
            pickle.dump(rec, f)
    print("unit complete", flush=True)


def report(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 500)
    rows, tabs = [], []
    for j, s in enumerate(mb.SETTINGS):
        sc = r1.all_scores(s, mil=True)
        n_new, eps = 0, []
        for e in ENCS:
            rec = records(path(e, s))
            n_new += len(rec)
            eps += [r["epochs"] for r in rec.values()]
            sc.update({(f"{e}|{ARM}", *k): r["s"] for k, r in rec.items()})
        expected = len(mb.draws_of(s, False)) * len(ENCS)
        print(f"{s}: refitted draws {n_new} of {expected}; epochs median {np.median(eps):.0f}, mean {np.mean(eps):.1f}, max {np.max(eps)}", flush=True)
        if n_new < expected:
            print("  incomplete, skipped")
            continue
        arms = [f"{e}|{a}" for e in ENCS for a in ("E_if3_cap", "E_uni_cap", "ABMIL", ARM)]
        cr = r1.crossed(s, sc, arms, NS)
        est, reps = cr.estimate(), cr.replicates(B, SEED + j)
        m5 = lambda a, b: [(f"{e}|{a}", f"{e}|{b}") for e in ENCS]
        pairs = {"stratified-ABMIL_full": m5("E_if3_cap", ARM), "stratified-ABMIL": m5("E_if3_cap", "ABMIL"), "ABMIL_full-ABMIL": m5(ARM, "ABMIL"), "ABMIL_full-mean": m5(ARM, "E_uni_cap")}
        pairs.update({f"{e}:stratified-ABMIL_full": (f"{e}|E_if3_cap", f"{e}|{ARM}") for e in ENCS})
        rows.append(({(c, s, n): v for (c, n), v in r1.contrast(est, pairs, NS).items()}, [{(c, s, n): v for (c, n), v in r1.contrast(b, pairs, NS).items()} for b in reps]))
        tabs += [dict(setting=s, arm=a, n=n, AUC=float(np.mean([est[(f"{e}|{a}", n)] for e in ENCS]))) for a in ("E_uni_cap", "ABMIL", ARM, "E_if3_cap") for n in NS]
    if not rows:
        return
    pt = {k: v for p, _ in rows for k, v in p.items()}
    bt = [{k: v for _, bb in rows for k, v in bb[b].items()} for b in range(B)]
    iv = r1.boot_table(pt, bt, "Matched label budget: ABMIL refitted on all n", "encoder means and per encoder, all settings")
    print("\nencoder-mean AUC\n" + pd.DataFrame(tabs).pivot_table(index="arm", columns=["setting", "n"], values="AUC").round(4).to_string(), flush=True)
    out = os.path.join(mb.ROOT, "results/structured")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame([dict(contrast=k[0], setting=k[1], n=k[2], est=pt[k], lo=iv[k][0], hi=iv[k][1]) for k in pt]).to_csv(os.path.join(out, "mil_refit_contrasts.csv"), index=False, float_format="%.5f")


if __name__ == "__main__":
    {"work": work, "report": report}[sys.argv[1]](None)
