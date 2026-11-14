#!/usr/bin/env python
"""Fetch model weights and HistGen annotations from Hugging Face.

Gated repos without access are recorded as BLOCKED and skipped, so rerun this
after access is granted. Weights stay in the shared HF cache; the commit hash of
each snapshot goes into models/MANIFEST.tsv.
"""
import csv
import os
import sys

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = [
    ("UNI2-h", "MahmoodLab/UNI2-h"),
    ("Virchow2", "paige-ai/Virchow2"),
    ("CONCH v1", "MahmoodLab/CONCH"),
    ("CONCH v1.5", "MahmoodLab/conchv1_5"),
    ("TITAN (bundles CONCH v1.5)", "MahmoodLab/TITAN"),
    ("FEATHER (CONCH v1.5)", "MahmoodLab/abmil.base.conch_v15.pc108-24k"),
    ("FEATHER (UNI2-h)", "MahmoodLab/abmil.base.uni_v2.pc108-24k"),
    ("Prov-GigaPath", "prov-gigapath/prov-gigapath"),
]
# TITAN's repo also carries pickled TCGA features; they are not needed and pickles execute on load.
IGNORE = ["*.pkl", "*.pickle", "*.ipynb"]
HISTGEN = ["annotation712_update.json", "annotation.json", "README.md"]


def failure(slot, repo, e):
    text = str(e)
    blocked = "403" in text or "401" in text or "Gated" in type(e).__name__
    return (slot, repo, "BLOCKED" if blocked else "ERROR", "", "", f"{type(e).__name__}: {text[:160]}".replace("\n", " "))


def main():
    api = HfApi()
    rows = []
    for slot, repo in MODELS:
        try:
            sha = api.model_info(repo).sha
            path = snapshot_download(repo, revision=sha, ignore_patterns=IGNORE)
            rows.append((slot, repo, "READY", sha, path, ""))
        except Exception as e:
            rows.append(failure(slot, repo, e))
        print(*rows[-1][:3], rows[-1][5], flush=True)

    out = os.path.join(ROOT, "data", "annotations", "histgen")
    try:
        for name in HISTGEN:
            hf_hub_download("david4real/HistGen", name, repo_type="dataset", local_dir=out)
        rows.append(("HistGen reports", "david4real/HistGen", "READY", api.dataset_info("david4real/HistGen").sha, out, ""))
    except Exception as e:
        rows.append(failure("HistGen reports", "david4real/HistGen", e))
    print(*rows[-1][:3], rows[-1][5], flush=True)

    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    with open(os.path.join(ROOT, "models", "MANIFEST.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["slot", "repo", "status", "revision", "path", "note"])
        w.writerows(rows)
    if any(r[2] == "ERROR" for r in rows):
        sys.exit(3)


if __name__ == "__main__":
    main()
