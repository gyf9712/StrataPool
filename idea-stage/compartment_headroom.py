"""How much could a perfect per-task reader choice add over the fixed arms? Sets the threshold in SELECTION_PROTOCOL.md. Reads task-level summaries already reported, no new fits."""
import os

import pandas as pd

ARMS = ["E_uni", "E_tum", "E_comp", "E_comp3", "E_if"]


def main():
    r = pd.read_csv(os.path.join("results/idea_pilot", "compartment_vs_embedding_aperio.tsv.gz"), sep="\t")
    r = r[r.arm.isin(ARMS)]
    tf = r.groupby(["n", "arm", "family", "task", "fold"]).within.mean().unstack("arm")
    t = tf.groupby(["n", "family", "task"]).mean()
    fam = t.groupby(["n", "family"]).mean()
    rows = {
        "fixed E_uni": fam.E_uni.groupby("n").mean(),
        "fixed E_comp": fam.E_comp.groupby("n").mean(),
        "fixed E_if": fam.E_if.groupby("n").mean(),
        "oracle per family": fam.max(axis=1).groupby("n").mean(),
        "oracle per task": t.max(axis=1).groupby(["n", "family"]).mean().groupby("n").mean(),
        "oracle per task and fold": tf.max(axis=1).groupby(["n", "family", "task"]).mean().groupby(["n", "family"]).mean().groupby("n").mean(),
    }
    print(pd.DataFrame(rows).T.round(4).to_string())
    print("\noracle per task - E_if, by family\n" + (t.max(axis=1) - t.E_if).groupby(["n", "family"]).mean().unstack("n").round(3).to_string())


if __name__ == "__main__":
    main()
