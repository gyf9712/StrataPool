"""Why the fixed arms did not reproduce: where they differ from the compartment run. Reads fixed arms only, no selector rows."""
import os

import numpy as np
import pandas as pd

ARMS = ("E_uni", "E_tum", "E_comp", "E_comp3", "E_if")
KEY = ["fold", "task", "n", "rep", "arm"]


def main():
    pd.set_option("display.width", 220, "display.max_rows", 200)
    new = pd.read_csv("results/idea_pilot/compartment_selection_aperio.tsv.gz", sep="\t", usecols=KEY + ["family", "within", "failed"])
    old = pd.read_csv("results/idea_pilot/compartment_vs_embedding_aperio.tsv.gz", sep="\t", usecols=KEY + ["within", "failed"])
    m = new[new.arm.isin(ARMS)].merge(old[old.arm.isin(ARMS)], on=KEY, suffixes=("", "_old"))
    m["gap"] = (m.within - m.within_old).abs()
    print("rows", len(m), "failed differs", int((m.failed != m.failed_old).sum()))
    print("\nby arm\n" + m.groupby("arm").gap.agg(mean="mean", max="max", diff_1e6=lambda g: (g > 1e-6).mean(), diff_1e3=lambda g: (g > 1e-3).mean()).round(6).to_string())
    print("\nby n\n" + m.groupby("n").gap.agg(mean="mean", max="max", diff_1e6=lambda g: (g > 1e-6).mean()).round(6).to_string())
    print("\nby fold\n" + m.groupby("fold").gap.agg(mean="mean", diff_1e6=lambda g: (g > 1e-6).mean()).round(6).to_string())
    bad = m[m.gap > 1e-6]
    print("\ndiffering rows", len(bad), "tasks touched", bad.task.nunique(), "of", m.task.nunique())
    print("largest gaps\n" + bad.nlargest(10, "gap")[KEY + ["within", "within_old"]].round(4).to_string(index=False))
    fam = lambda c: m.groupby(["n", "arm", "family", "task", "fold"])[c].mean().groupby(["n", "arm", "family", "task"]).mean().groupby(["n", "arm", "family"]).mean().groupby(["n", "arm"]).mean().unstack("arm")
    print("\nfamily-balanced, new - old\n" + (fam("within") - fam("within_old")).round(6).to_string())


if __name__ == "__main__":
    main()
