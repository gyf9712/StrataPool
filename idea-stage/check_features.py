#!/usr/bin/env python
"""Report access and sizes of public precomputed feature repositories. Downloads nothing but metadata."""
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

api = HfApi()
print("account has a token:", api.token is not None if hasattr(api, "token") else "unknown")
for repo in ("MahmoodLab/UNI2-h-features", "MahmoodLab/Patho-Bench"):
    try:
        info = api.dataset_info(repo, files_metadata=True)
    except Exception as e:
        print(repo, "listing failed:", type(e).__name__)
        continue
    files = [(s.rfilename, s.size or 0) for s in info.siblings]
    print(repo, "files", len(files), "total GB", round(sum(s for _, s in files) / 1e9, 1), "gated", getattr(info, "gated", None))
    for name, size in sorted(files)[:90]:
        if name.endswith((".tar.gz", ".tar", ".zip")):
            print(" ", name, round(size / 1e9, 2), "GB")
    tars = [n for n, _ in files if n.endswith(".tar.gz")] or [n for n, _ in files]
    if tars:
        try:
            meta = get_hf_file_metadata(hf_hub_url(repo, tars[0], repo_type="dataset"))
            print(repo, "ACCESS OK on", tars[0], meta.size)
        except Exception as e:
            print(repo, "ACCESS FAILED:", type(e).__name__)
