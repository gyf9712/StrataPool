#!/usr/bin/env python
"""Post-hoc sensitivity of the Prov-GigaPath slide encoder (METHOD_BENCHMARK_PROTOCOL.md change log, 2026-11-11).

extract COORD COHORT   COORD in {c20, lv0}. One forward pass per slide copied from the official LongNetViT.forward,
                       saving class token and token mean (both after LayerNorm) at layers 6 and 12. GPU, fp16 autocast.
bf16 COHORT            c20, layer-12 class token under bf16 autocast, for a label-free agreement check against fp16.
readout                ridge readout of the 8 variants with the main plan; AUC tables and D = E_if3(gigapath) - variant
                       with max-T simultaneous intervals. Descriptive only. CPU.
Summaries only; embeddings and scores stay on HPC.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_benchmark as mb  # noqa: E402

bs, fb, fx, hq, sel = mb.bs, mb.fb, mb.fx, mb.hq, mb.sel
OUT = os.path.join(mb.SLIDE, "gigapath_sens")
COORDS = ("c20", "lv0")
READS = ("cls6", "cls12", "mean6", "mean12")
VARIANTS = [f"G_{c}_{r}" for c in COORDS for r in READS]


def load_model():
    import torch
    import gigapath.slide_encoder as se
    from huggingface_hub import hf_hub_download
    return se.create_model(hf_hub_download("prov-gigapath/prov-gigapath", "slide_encoder.pth"), "gigapath_slide_enc12l768d", 1536).to("cuda").eval(), torch


def forward_all(model, torch, x, coords):
    """Official LongNetViT.forward with return_all_hiddens; returns {read: vector}."""
    x = model.patch_embed(x)
    pos = model.coords_to_pos(coords, model.tile_size)
    x = x + model.pos_embed[:, pos, :].squeeze(0)
    cls_token = model.cls_token + model.pos_embed[:, :1, :]
    x = torch.cat((cls_token.expand(x.shape[0], -1, -1), x), dim=1)
    xs = model.encoder(src_tokens=None, token_embeddings=x, return_all_hiddens=True)["encoder_states"]
    assert len(xs) == 13, len(xs)
    out = {}
    for layer in (6, 12):
        h = xs[layer]
        out[f"cls{layer}"] = model.norm(h)[:, 0]
        out[f"mean{layer}"] = model.norm(h[:, 1:, :].mean(dim=1))
    return out


def coords_of(kind, xy, lv0):
    """Returns (coords, status): status 0 as is, 1 shifted to origin, 2 still outside the 1000 x 1000 grid after the shift,
    so 20x units are used for that slide (the official model cannot represent it at level 0)."""
    if kind == "c20":
        return xy * 256.0 / lv0, 0
    c = xy.astype(np.float64)
    ok = lambda z: np.floor(z / 256).min() >= 0 and np.floor(z / 256).max() < 1000
    if ok(c):
        return c, 0
    c = c - c.min(0)
    if ok(c):
        return c, 1
    return xy * 256.0 / lv0, 2


def extract(kind, cohort):
    model, torch = load_model()
    os.makedirs(OUT, exist_ok=True)
    parts, status, steps = {}, [], []
    for r in fx.slides(cohort).itertuples():
        x, xy, lv0 = hq.read("gigapath", r.slide_key)
        c, s = coords_of(kind, xy, lv0)
        status.append(s)
        steps.append(np.median(np.diff(np.unique(np.round(c[:, 0])))))
        with torch.autocast("cuda", dtype=torch.float16), torch.inference_mode():
            o = forward_all(model, torch, torch.from_numpy(x)[None].to("cuda"), torch.from_numpy(c)[None].float().to("cuda"))
        e = {k: v.float().cpu().numpy().reshape(-1) for k, v in o.items()}
        assert all(v.shape == (768,) and np.isfinite(v).all() for v in e.values()), r.slide_key[:30]
        parts.setdefault(hq.pid_of(cohort, r.slide_key), []).append(e)
    names = sorted(parts)
    np.savez(os.path.join(OUT, f"{kind}_{cohort}.npz"), names=np.array(names),
             **{k: np.array([np.mean([e[k] for e in parts[p]], 0) for p in names], np.float32) for k in READS})
    st = np.array(status)
    print(f"{kind} {cohort}: {len(names)} patients, {len(steps)} slides, shifted to origin {(st == 1).sum()}, "
          f"20x fallback (too large for the grid at level 0) {(st == 2).sum()}, grid step median {np.median(steps)} "
          f"range {np.min(steps)} to {np.max(steps)}", flush=True)


def bf16(cohort):
    model, torch = load_model()
    old_n, old_X = mb.load_slide("gigapath", cohort)
    parts = {}
    for r in fx.slides(cohort).itertuples():
        x, xy, lv0 = hq.read("gigapath", r.slide_key)
        c, _ = coords_of("c20", xy, lv0)
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            o = forward_all(model, torch, torch.from_numpy(x)[None].to("cuda"), torch.from_numpy(c)[None].float().to("cuda"))
        parts.setdefault(hq.pid_of(cohort, r.slide_key), []).append(o["cls12"].float().cpu().numpy().reshape(-1))
    X = np.array([np.mean(parts[p], 0) for p in old_n])
    A, Bm = old_X - old_X.mean(0), X - X.mean(0)
    cos = (A * Bm).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(Bm, axis=1)
    print(f"bf16 vs fp16 {cohort} (c20, layer-12 class token, centred): per-patient cosine median {np.median(cos):.4f}, "
          f"5th percentile {np.percentile(cos, 5):.4f}, min {cos.min():.4f}", flush=True)


def arms_of(cohort):
    names = mb.names_of(cohort)
    arms = {}
    for kind in COORDS:
        z = np.load(os.path.join(OUT, f"{kind}_{cohort}.npz"), allow_pickle=True)
        pos = {str(n): i for i, n in enumerate(z["names"])}
        i = np.array([pos[n] for n in names])
        for r in READS:
            arms[f"G_{kind}_{r}"] = (z[r].astype(np.float64)[i], None)
    return arms


def scores_for(setting, A):
    out = {}
    plan = [d for d in mb.load_plan(setting) if d["idx"] is not None]
    if "_to_" in setting:
        x = setting.split("_to_")[1]
        Yt = mb.setup("tcga")[1]
        n_t = len(Yt)
        joined = {a: mb.join(A["tcga"][a], A[x][a]) for a in VARIANTS}
        train = np.r_[np.ones(n_t, bool), np.zeros(len(A[x][VARIANTS[0]][0]), bool)]
        K = {a: mb.kernel(E, C, train, False) for a, (E, C) in joined.items()}
        for d in plan:
            y = Yt[d["task"]].values[d["idx"]]
            for a, M in K.items():
                out[(a, 0, d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"] + n_t, y * 2 - 1)[1]
    else:
        meta, Y, folds = mb.setup(setting)
        cur = None
        for d in plan:
            if cur != d["fold"]:
                train = folds != d["fold"]
                K = {a: mb.kernel(E, C, train, False) for a, (E, C) in A[setting].items()}
                cur = d["fold"]
            y = Y[d["task"]].values[d["idx"]]
            for a, M in K.items():
                out[(a, d["fold"], d["task"], d["n"], d["rep"])] = sel.fit(M, d["idx"], d["te"], y * 2 - 1)[1]
    return out


def crossed(setting, sc, arms, ns):
    plan = [d for d in mb.load_plan(setting) if d["idx"] is not None]
    te_of = {(d["fold"], d["task"]): d["te"] for d in plan}
    c = setting.split("_to_")[-1]
    names = mb.names_of(c)
    Y, sites = fb.tasks(pd.Index(names, name="patient_id")), mb.sites_of(c, names)
    got = {k[0] for k in sc}
    assert set(arms) <= got, set(arms) - got
    return bs.Crossed(sc, lambda f, t: (te_of[(f, t)], Y[t].values[te_of[(f, t)]]), sites, arms, ns)


def readout(_):
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 500)
    A = {c: arms_of(c) for c in ("tcga", "sr386", "cptac")}
    ref = ["S_gigapath", "gigapath|E_uni", "gigapath|E_if3"]
    point, boot = {}, {}
    for setting in ("tcga", "sr386", "tcga_to_sr386", "tcga_to_cptac"):
        sc = scores_for(setting, A)
        with open(os.path.join(mb.MB, "scores", f"readout_{setting}.pkl"), "rb") as f:
            old = pickle.load(f)
        sc.update({k: v for k, v in old.items() if k[0] in ref})
        with open(os.path.join(mb.MB, "scores", f"gigapath_sens_{setting}.pkl"), "wb") as f:
            pickle.dump({k: v for k, v in sc.items() if k[0] in VARIANTS}, f)
        arms = ref + VARIANTS
        if "_to_" in setting:
            cr = crossed(setting, sc, arms, mb.SIZES)
            print(f"\n===== {setting}: task-balanced AUC (columns n)\n" + pd.Series(cr.estimate()).unstack(1).round(4).to_string(), flush=True)
            continue
        cr = crossed(setting, sc, arms, mb.MIL_SIZES)
        point[setting], boot[setting] = cr.estimate(), cr.replicates(mb.B, mb.SEED + 61 + (setting == "sr386"))
        print(f"\n===== {setting}: task-balanced site-centred AUC (columns n)\n" + pd.Series(point[setting]).unstack(1).round(4).to_string(), flush=True)
    dp = {(v, c, n): point[c][("gigapath|E_if3", n)] - point[c][(v, n)] for v in VARIANTS for c in ("tcga", "sr386") for n in mb.MIL_SIZES}
    db = [{(v, c, n): boot[c][b][("gigapath|E_if3", n)] - boot[c][b][(v, n)] for (v, c, n) in dp} for b in range(mb.B)]
    iv, cval = bs.max_t(dp, db)
    rows = [dict(variant=v, cohort=c, n=n, D=round(dp[(v, c, n)], 4), simultaneous_95=tuple(round(x, 4) for x in iv[(v, c, n)])) for (v, c, n) in dp]
    print(f"\nD = E_if3(Prov-GigaPath) - variant; max-T over {len(dp)} comparisons, c = {cval:.3f} (post hoc, descriptive)\n" + pd.DataFrame(rows).to_string(index=False), flush=True)
    best = max(VARIANTS, key=lambda v: np.mean([point[c][(v, n)] for c in ("tcga", "sr386") for n in mb.MIL_SIZES]))
    print("best variant by mean AUC over the 4 settings:", best, "mean D", round(np.mean([dp[(best, c, n)] for c in ("tcga", "sr386") for n in mb.MIL_SIZES]), 4), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "extract":
        extract(sys.argv[2], sys.argv[3])
    elif mode == "bf16":
        bf16(sys.argv[2])
    elif mode == "readout":
        readout(None)
