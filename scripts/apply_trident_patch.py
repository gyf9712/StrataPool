#!/usr/bin/env python
"""Make TRIDENT tile at true physical scale, on the pinned checkout in third_party/TRIDENT.

Upstream rounds mpp to a standard magnification, so a 512 px tile at 20x covers 228 um on
SurGen and 238 um on TCGA Mirax slides instead of 256 um. Every edit must match exactly
once, so a changed upstream fails loudly instead of being half patched. The script is
idempotent. It writes third_party/trident_physical_scale.patch as the provenance record.

The rounded behaviour stays reachable: set wsi.mag to a rounded value before coords
extraction, as the pilot does for its scale comparison.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "third_party", "TRIDENT")
PINNED = "bdeeb74"

EDITS = [
    ("trident/wsi_objects/WSI.py",
     """        if mpp_x is not None:
            if mpp_x < 0.16:
                return 80
            elif mpp_x < 0.2:
                return 60
            elif mpp_x < 0.3:
                return 40
            elif mpp_x < 0.6:
                return 20
            elif mpp_x < 1.2:
                return 10
            elif mpp_x < 2.4:
                return 5
            else:
                raise ValueError(f"Identified mpp is very low: mpp={mpp_x}. Most WSIs are at 20x, 40x magnification.")
""",
     """        if mpp_x is not None:
            # crc_wsi_repr: exact magnification, so tiles have the same physical size on every scanner.
            if mpp_x >= 2.4:
                raise ValueError(f"Identified mpp is very low: mpp={mpp_x}. Most WSIs are at 20x, 40x magnification.")
            return 10.0 / mpp_x
"""),
    ("trident/IO.py",
     "        'patch_size_level0': patch_size * src_mag // target_mag, # Reference frame: level0\n",
     "        # crc_wsi_repr: round, matching WSIPatcher.patch_size_src; floor division can be 1 px short.\n"
     "        'patch_size_level0': int(round(patch_size * src_mag / target_mag)), # Reference frame: level0\n"),
    ("trident/wsi_objects/WSIPatcher.py",
     "        level_downsample = int(self.wsi.level_downsamples[level])\n",
     "        # crc_wsi_repr: keep the true factor; truncating 3.99 to 3 reads a tile a third too wide.\n"
     "        level_downsample = float(self.wsi.level_downsamples[level])\n"),
    ("trident/wsi_objects/WSIPatcher.py",
     "            mask = self.mask.simplify(tolerance=self.patch_size_target / 4, preserve_topology=True)\n",
     "            # crc_wsi_repr: the mask is in level-0 pixels, so the tolerance must be too.\n"
     "            mask = self.mask.simplify(tolerance=self.patch_size_src / 4, preserve_topology=True)\n"),
]


def main():
    head = subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    if head != PINNED:
        sys.exit(f"TRIDENT is at {head}, patch was written for {PINNED}")
    for rel, old, new in EDITS:
        path = os.path.join(REPO, rel)
        with open(path, newline="") as f:
            text = f.read()
        eol = "\r\n" if "\r\n" in text else "\n"
        o, n = old.replace("\n", eol), new.replace("\n", eol)
        if text.count(n) == 1 and text.count(o) == 0:
            print("already patched:", rel, new.splitlines()[0].strip()[:60])
            continue
        if text.count(o) != 1:
            sys.exit(f"{rel}: expected exactly one match, found {text.count(o)}: {old.splitlines()[0]!r}")
        with open(path, "w", newline="") as f:
            f.write(text.replace(o, n))
        print("patched:", rel, new.splitlines()[0].strip()[:60])
    diff = subprocess.check_output(["git", "-C", REPO, "diff"], text=True)
    with open(os.path.join(ROOT, "third_party", "trident_physical_scale.patch"), "w") as f:
        f.write(diff)
    print(diff)


if __name__ == "__main__":
    main()
