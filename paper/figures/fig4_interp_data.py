#!/usr/bin/env python
"""Tile- and stratum-level contributions for Fig. 4 (compute node only). Prov-GigaPath features (not UNI2-h), TCGA-CRC, MSI/dMMR.

Both readouts are linear in the tile embeddings, so each tile's contribution to the slide score is exact:
  stratified (main readout, tumour/stroma/other + two interface strata): c_t = sum over strata b containing t of
      w_b . (x_t - mu_b) / (s_b * n_b), where mu_b, s_b are the training centring and scale of block b and n_b its tile count;
  mean pooling: c_t = w . (x_t - mu) / (s * T).
Contributions sum to the slide score (up to the intercept). Readouts are fitted per held-out site fold on all labelled patients of
the other folds (out-of-fold scores). Two example slides with correct, confident out-of-fold predictions are chosen by a fixed rule:
the MSI/dMMR patient with the highest stratified score and the non-MSI patient with the lowest, among slides with 4,000-15,000 tiles,
all three tissue strata present, a single tissue section and no pen ink. Writes results/figures/fig4_interp/ (identifiers only in provenance.txt, which stays on HPC).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "idea-stage"))
import method_benchmark as mb  # noqa: E402
import review_r1 as r1  # noqa: E402
import idea_pilot as ip  # noqa: E402

fb, fx, hq, cf, cv = mb.fb, mb.fx, mb.hq, mb.cf, mb.cv
ENC, TASK, COH = "gigapath", "MSI_or_dMMR", "tcga"
OUT = os.path.join(mb.ROOT, "results/figures/fig4_interp")
BLOCKS = ("tum", "str", "oth", "ft", "fh")


def block_arrays(C):
    return {"tum": C["comp"][:, 0], "str": C["comp"][:, 1], "oth": C["comp"][:, 3], "ft": C["iface"][:, 0], "fh": C["iface"][:, 1]}


def scale_params(Bk, train):
    mu = np.nanmean(Bk[train], 0)
    sd = np.nanstd(Bk[train], 0).mean() + 1e-9
    return mu, sd


def main():
    import openslide
    os.makedirs(OUT, exist_ok=True)
    names = mb.names_of(COH)
    _, Y, folds = mb.setup(COH)
    E, C, bt, it = r1.native(ENC, COH, names)
    blocks = block_arrays(C)
    y_all = Y[TASK].values
    lab = ~np.isnan(y_all)
    oof_s, oof_u = np.full(len(names), np.nan), np.full(len(names), np.nan)
    contrib_b = np.full((len(names), len(BLOCKS)), np.nan)
    fits = {}
    for f in np.unique(folds):
        train = folds != f
        tr = train & lab
        te = (folds == f) & lab
        params = {b: scale_params(blocks[b], train) for b in BLOCKS}
        Z = {b: np.nan_to_num((blocks[b] - params[b][0]) / params[b][1]) for b in BLOCKS}
        Zc = np.concatenate([Z[b] for b in BLOCKS], 1)
        w, _ = ip.evidence_fit(Zc[tr], y_all[tr] * 2 - 1)
        d = Z["tum"].shape[1]
        wb = {b: w[i * d:(i + 1) * d] for i, b in enumerate(BLOCKS)}
        oof_s[te] = Zc[te] @ w
        contrib_b[te] = np.stack([Z[b][te] @ wb[b] for b in BLOCKS], 1)
        mu_u, sd_u = E[train].mean(0), E[train].std(0).mean() + 1e-9
        Zu = (E - mu_u) / sd_u
        wu, _ = ip.evidence_fit(Zu[tr], y_all[tr] * 2 - 1)
        oof_u[te] = Zu[te] @ wu
        fits[f] = dict(params=params, wb=wb, mu_u=mu_u, sd_u=sd_u, wu=wu)
    auc_s, auc_u = roc_auc_score(y_all[lab], oof_s[lab]), roc_auc_score(y_all[lab], oof_u[lab])
    print(f"out-of-fold AUC, all labelled TCGA patients (training on full folds): stratified {auc_s:.3f}, mean pooling {auc_u:.3f}", flush=True)
    pd.DataFrame({"label": y_all[lab].astype(int), "score_strat": oof_s[lab], "score_mean": oof_u[lab],
                  **{f"contrib_{b}": contrib_b[lab, i] for i, b in enumerate(BLOCKS)}}).to_csv(os.path.join(OUT, "strata_contrib.csv"), index=False, float_format="%.5f")
    # example slides
    key_of = {hq.pid_of(COH, r.slide_key): r for r in fx.slides(COH).itertuples()}
    ok = lab & (bt[:, [0, 1, 3]] >= cf.MIN_TILES).all(1)
    tiles_n = {}
    for i in np.where(ok)[0]:
        try:
            tiles_n[i] = len(hq.read(ENC, key_of[names[i]].slide_key)[0])
        except (OSError, KeyError, AssertionError):
            pass
    cand = [i for i, n in tiles_n.items() if 4000 <= n <= 15000]
    pos = [i for i in cand if y_all[i] == 1]
    neg = [i for i in cand if y_all[i] == 0]
    def clean(i):
        """Single tissue section (thumbnail aspect <= 1.8) and no pen ink (saturated blue, green or red pixels < 0.3%)."""
        th = np.asarray(openslide.OpenSlide(key_of[names[i]].path).get_thumbnail((800, 800)).convert("RGB")).astype(int)
        R, G, B = th[..., 0], th[..., 1], th[..., 2]
        ink = ((B > R + 40) & (B > G + 20)) | ((G > R + 25) & (G > B)) | ((R > 150) & (G < 70) & (B < 70))
        aspect = max(th.shape[:2]) / min(th.shape[:2])
        return aspect <= 1.8 and ink.mean() < 0.003
    picks = {}
    for tag, order in (("msi", sorted(pos, key=lambda i: -oof_s[i])), ("mss", sorted(neg, key=lambda i: oof_s[i]))):
        picks[tag] = next(i for i in order[:40] if clean(i))
    print("picked ranks among candidates:", {t: (sorted(pos, key=lambda i: -oof_s[i]) if t == "msi" else sorted(neg, key=lambda i: oof_s[i])).index(i) for t, i in picks.items()}, flush=True)
    head = fb.head_of(ENC)
    summary = dict(auc_strat_oof=auc_s, auc_mean_oof=auc_u, encoder=ENC, task=TASK)
    prov = []
    for tag, i in picks.items():
        r = key_of[names[i]]
        fp = fits[folds[i]]
        x, xy, lv0 = hq.read(ENC, r.slide_key)
        g = hq.groups(x, head)
        a, b_, _ = cf.interface(xy, g == 0, (g == 1) | (g == 2))
        member = {"tum": g == 0, "str": g == 1, "oth": g == 3, "ft": a, "fh": b_}
        cs = np.zeros(len(x))
        gap = 0.0
        for b in BLOCKS:
            m = member[b]
            if m.sum() < cf.MIN_TILES:
                continue
            mu, sd = fp["params"][b]
            gap = max(gap, float(np.abs(x[m].mean(0) - blocks[b][i]).max()))
            cs[m] += ((x[m] - mu) / sd) @ fp["wb"][b] / m.sum()
        cu = ((x - fp["mu_u"]) / fp["sd_u"]) @ fp["wu"] / len(x)
        print(f"{tag}: tiles {len(x)}, label {int(y_all[i])}, stratified score {oof_s[i]:.3f} (sum of tiles {cs.sum():.3f}), "
              f"mean-pooling score {oof_u[i]:.3f} (sum {cu.sum():.3f}), max |recomputed - stored block mean| {gap:.2e}", flush=True)
        s = openslide.OpenSlide(r.path)
        thumb = s.get_thumbnail((1600, 1600))
        sc = thumb.size[0] / s.dimensions[0]
        thumb.save(os.path.join(OUT, f"thumb_{tag}.png"))
        np.savez(os.path.join(OUT, f"tiles_{tag}.npz"), xy=(xy * sc).astype(np.float32), size=np.float32(lv0 * sc), group=g.astype(np.int8),
                 iface_tumour=a, iface_host=b_, contrib_strat=cs.astype(np.float32), contrib_mean=cu.astype(np.float32),
                 um_per_px=np.float32(float(s.properties.get("openslide.mpp-x", "nan")) / sc))
        summary[tag] = dict(label=int(y_all[i]), score_strat=float(oof_s[i]), score_mean=float(oof_u[i]),
                            pct_strat=float((oof_s[lab] < oof_s[i]).mean()), pct_mean=float((oof_u[lab] < oof_u[i]).mean()),
                            stratum_contrib={b: float(contrib_b[i, k]) for k, b in enumerate(BLOCKS)})
        prov.append(f"{tag} {r.slide_key}")
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(OUT, "provenance.txt"), "w") as fh:
        fh.write("\n".join(prov) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
