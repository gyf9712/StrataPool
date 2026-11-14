#!/usr/bin/env python
"""Build download manifests under manifests/. Subcommands: tcga surgen labels cptac all."""
import csv
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "manifests")
GDC = "https://api.gdc.cancer.gov"
EBI = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/"
CBIO = "https://datahub.assets.cbioportal.org/"
PROJECTS = ["TCGA-COAD", "TCGA-READ"]


def write_tsv(name, rows, cols=("url", "rel_path", "size", "md5")):
    path = os.path.join(OUT, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows", flush=True)
    return path


def gdc_files(filters, fields):
    body = json.dumps({"filters": filters, "fields": fields, "format": "JSON", "size": 10000}).encode()
    req = urllib.request.Request(f"{GDC}/files", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["data"]["hits"]


def in_filter(field, values):
    return {"op": "in", "content": {"field": field, "value": values}}


def tcga():
    hits = gdc_files({"op": "and", "content": [
        in_filter("cases.project.project_id", PROJECTS),
        in_filter("data_type", ["Slide Image"]),
        in_filter("experimental_strategy", ["Diagnostic Slide"]),
    ]}, "file_id,file_name,file_size,md5sum,cases.submitter_id,cases.project.project_id")
    rows = []
    for h in hits:
        case = h["cases"][0]
        project = case["project"]["project_id"]
        barcode = case["submitter_id"]
        rows.append({
            "url": f"{GDC}/data/{h['file_id']}",
            "rel_path": f"{project}/{h['file_name']}",
            "size": h["file_size"], "md5": h["md5sum"],
            "project": project, "case": barcode, "tss": barcode.split("-")[1],
            "slide_id": h["file_name"].rsplit(".", 1)[0],
        })
    rows.sort(key=lambda r: r["rel_path"])
    write_tsv("tcga_coadread_dx.tsv", rows)
    write_tsv("tcga_coadread_dx.meta.tsv", rows, ("slide_id", "case", "project", "tss", "size", "md5"))
    print(f"  total {sum(int(r['size']) for r in rows) / 1e9:.1f} GB, "
          f"{len({r['case'] for r in rows})} cases, {len({r['tss'] for r in rows})} sites")


def surgen():
    rows = []
    pat = re.compile(r'<a href="([^"?/][^"]*\.czi)">')
    for sub in ("SR386_WSIs", "SR1482_WSIs"):
        with urllib.request.urlopen(f"{EBI}{sub}/", timeout=120) as r:
            names = pat.findall(r.read().decode())
        rows += [{"url": f"{EBI}{sub}/{n}", "rel_path": f"{sub}/{n}", "size": "", "md5": ""} for n in names]
    write_tsv("surgen_czi.tsv", rows)


def labels():
    rows = [{"url": f"{EBI}{n}", "rel_path": f"surgen/{n}", "size": "", "md5": ""}
            for n in ("SR386_labels.csv", "SR1482_labels.csv", "wsi_file_paths.tsv")]
    rows += [{"url": f"{CBIO}{n}.tar.gz", "rel_path": f"cbioportal/{n}.tar.gz", "size": "", "md5": ""}
             for n in ("coadread_tcga_pan_can_atlas_2018", "coad_cptac_2019")]
    hits = gdc_files({"op": "and", "content": [
        in_filter("cases.project.project_id", PROJECTS),
        in_filter("data_format", ["BCR Biotab"]),
    ]}, "file_id,file_name,file_size,md5sum")
    rows += [{"url": f"{GDC}/data/{h['file_id']}", "rel_path": f"tcga_biotab/{h['file_name']}",
              "size": h["file_size"], "md5": h["md5sum"]}
             for h in hits if re.search(r"clinical_(drug|patient|follow_up|radiation)", h["file_name"])]
    write_tsv("labels.tsv", rows)


def cptac():
    from idc_index import IDCClient
    c = IDCClient()
    df = c.index[(c.index["collection_id"] == "cptac_coad") & (c.index["Modality"] == "SM")]
    if df.empty:
        sys.exit("IDC index has no SM series for cptac_coad")
    cols = ["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "series_size_MB", "instanceCount"]
    cols = [x for x in cols if x in df.columns]
    df = df[cols].sort_values(["PatientID", "SeriesInstanceUID"])
    df.to_csv(os.path.join(OUT, "cptac_coad_idc.tsv"), sep="\t", index=False)
    print(f"cptac_coad_idc.tsv: {len(df)} SM series, {df['PatientID'].nunique()} patients, "
          f"{df['series_size_MB'].sum() / 1e3:.1f} GB, idc_index {c.get_idc_version()}", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = {"tcga": tcga, "surgen": surgen, "labels": labels, "cptac": cptac}
    for name in (jobs if sys.argv[1:] == ["all"] else sys.argv[1:]):
        jobs[name]()
