#!/bin/bash
# Run from the login node: only bsub, no Python. Downloads start once env and manifests are done.
set -e
cd /path/to/crc_wsi_repr/jobs
bsub < 00_env.sh
bsub -w 'done(crc_env)' < 01_manifests_labels.sh
bsub -w 'done(crc_env)' < 02_models.sh
bsub -w 'done(crc_env)' < 02b_flash_attn.sh
bsub -w 'done(crc_models) && done(crc_flash)' < 07_smoke_models.sh
bsub -w 'done(crc_manifests)' < 03_tcga.sh
bsub -w 'done(crc_manifests)' < 04_cptac.sh
bsub -w 'done(crc_manifests)' < 05_surgen.sh
bsub -w 'ended(crc_tcga) && ended(crc_cptac) && ended(crc_surgen)' < 06_verify.sh
