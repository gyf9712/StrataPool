#!/usr/bin/env python
"""Keep the HistGen reports that match TCGA-COAD/READ diagnostic slides."""
import argparse
import collections
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotation", default=os.path.join(ROOT, "data/annotations/histgen/annotation712_update.json"))
    ap.add_argument("--meta", default=os.path.join(ROOT, "manifests/tcga_coadread_dx.meta.tsv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/annotations/histgen/coadread_reports.jsonl"))
    a = ap.parse_args()

    with open(a.meta, newline="") as f:
        meta = {r["slide_id"]: r for r in csv.DictReader(f, delimiter="\t")}
    by_case = collections.defaultdict(list)
    for r in meta.values():
        by_case[r["case"]].append(r)
    with open(a.annotation) as f:
        ann = json.load(f)

    keys, projects, splits = collections.Counter(), collections.Counter(), collections.Counter()
    n, exact, seen_cases = 0, 0, set()
    with open(a.out, "w") as f:
        for split, items in ann.items():
            for e in items:
                keys.update(e.keys())
                sid = e["id"]
                hit = meta.get(sid)
                case = sid[:12]
                if hit is None and case not in by_case:
                    continue
                exact += hit is not None
                project = (hit or by_case[case][0])["project"]
                extra = {k: v for k, v in e.items() if k not in ("id", "image_path", "split")}
                f.write(json.dumps({"slide_id": sid, "case": case, "project": project,
                                    "exact_slide_match": hit is not None, "histgen_split": split, **extra}) + "\n")
                n += 1
                projects[project] += 1
                splits[split] += 1
                seen_cases.add(case)
    print(f"reports kept {n} ({exact} exact slide match), cases {len(seen_cases)} of {len(by_case)} with a DX slide")
    print("projects", dict(projects), "histgen splits", dict(splits))
    print("entry fields", dict(keys))
    if not any("keyword" in k.lower() for k in keys):
        print("NOTE: no keyword field in this annotation file")


if __name__ == "__main__":
    main()
