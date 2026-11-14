"""Label-free diagnostics of slide-level FM embeddings (no labels read): spread, collapse and site signal.

Written after MB_REPORT showed S_gigapath near AUC .52 in every cohort, to see whether the embeddings are collapsed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import method_benchmark as mb  # noqa: E402

for name in ("gigapath", "titan"):
    for cohort in ("tcga", "sr386", "cptac"):
        names, X = mb.load_slide(name, cohort)
        Xc = X - X.mean(0)
        sd = X.std(0)
        s = np.linalg.svd(Xc, compute_uv=False) ** 2
        ev = s / s.sum()
        U = X / np.linalg.norm(X, axis=1, keepdims=True)
        cos = U @ U.T
        off = cos[~np.eye(len(U), dtype=bool)]
        Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
        sz = np.linalg.svd(Z, compute_uv=False) ** 2
        eff_rank = float(np.exp(-(sz / sz.sum() * np.log(sz / sz.sum() + 1e-300)).sum()))
        print(f"{name:9s} {cohort:6s} n {len(X):4d} | norm median {np.median(np.linalg.norm(X, axis=1)):.3g} | "
              f"dim sd median {np.median(sd):.3g} max {sd.max():.3g} max/median {sd.max() / np.median(sd):.1f} | "
              f"PC1-3 share {ev[:3].round(3).tolist()} | mean pairwise cosine {off.mean():.4f} (min {off.min():.4f}) | "
              f"standardised effective rank {eff_rank:.1f}", flush=True)
