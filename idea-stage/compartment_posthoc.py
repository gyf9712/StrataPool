"""Post hoc contrasts on the compartment comparison, not in the protocol. Reads task-level summaries only."""
import os

import numpy as np
import pandas as pd

SEED = 20261103
PAIRS = (("E_if", "E_uni"), ("E_if", "T3"), ("E_comp3", "T3"), ("E_tum", "T3"), ("E_tum", "E_comp"), ("E_if", "E_comp3"))
MOLECULAR = ["MSI", "RAS", "drivers", "RNA"]


def main():
    r = pd.read_csv(os.path.join("results/idea_pilot", "compartment_vs_embedding_aperio.tsv.gz"), sep="\t")
    boot = np.random.default_rng(SEED)
    wide = r.groupby(["n", "arm", "family", "task", "fold"]).within.mean().groupby(["n", "arm", "family", "task"]).mean().groupby(["n", "arm", "family"]).mean().unstack("arm")
    for a, b in PAIRS:
        for n, g in wide.groupby(level="n"):
            d = (g[a] - g[b]).dropna().values
            bs = [boot.choice(d, len(d)).mean() for _ in range(2000)]
            print(f"{a:8s} - {b:7s} n={n:3d}: {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    print("\nE_tum - E_comp by family, within")
    print((wide["E_tum"] - wide["E_comp"]).unstack("n").round(3).to_string())
    best = wide[["E_uni", "E_tum", "E_comp", "E_if"]].idxmax(axis=1).unstack("n")
    print("\nbest embedding arm by family, within\n" + best.to_string())
    print("\nE_if - T3 by family, within")
    print((wide["E_if"] - wide["T3"]).unstack("n").round(3).to_string())


if __name__ == "__main__":
    main()
