"""Mean AUC per task on TCGA Aperio from the selection run, sorted by within-site AUC at n=100. Task-level summaries only, no new fitting."""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, "results/idea_pilot/compartment_selection_aperio.tsv.gz"), sep="\t", usecols=["family", "task", "n", "arm", "auc", "within", "failed"])
d = d[d.failed == 0]
pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_columns", 40)
for metric in ("within", "auc"):
    t = d[d.arm.isin(["E_uni", "E_if"])].groupby(["family", "task", "arm", "n"])[metric].mean().unstack(["arm", "n"]).round(3)
    t.columns = [f"{a}_{n}" for a, n in t.columns]
    print(f"\n===== {metric}\n" + t.sort_values("E_if_100", ascending=False).to_string())
best = d[d.n == 100].groupby(["task", "arm"]).within.mean().unstack().round(3)
print("\n===== best arm per task at n=100, within\n" + pd.DataFrame(dict(arm=best.idxmax(1), within=best.max(1))).sort_values("within", ascending=False).head(15).to_string())
