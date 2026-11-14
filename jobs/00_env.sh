#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_env
#BSUB -o /path/to/crc_wsi_repr/logs/%J.env.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.env.err
#
# Builds the wsi_repr env and pins third-party repos. The older wsi_gpu_env is left untouched:
# TRIDENT needs transformers>=4.51 and Python>=3.10 with newer torch than that env has.
source /path/to/crc_wsi_repr/jobs/common.sh
set -eo pipefail

mkdir -p third_party
: > third_party/REVISIONS.tsv
for spec in \
    TRIDENT=https://github.com/mahmoodlab/TRIDENT.git \
    TITAN=https://github.com/mahmoodlab/TITAN.git \
    prov-gigapath=https://github.com/prov-gigapath/prov-gigapath.git \
    CONCH=https://github.com/MahmoodLab/CONCH.git \
    HistGen=https://github.com/dddavid4real/HistGen.git \
    SurGen-Dataset=https://github.com/CraigMyles/SurGen-Dataset.git; do
    name=${spec%%=*}; url=${spec#*=}
    if [ ! -d "third_party/$name/.git" ]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:limit=20m "$url" "third_party/$name"
    fi
    printf '%s\t%s\t%s\n' "$name" "$url" "$(git -C "third_party/$name" rev-parse HEAD)" >> third_party/REVISIONS.tsv
done

if ! conda env list | grep -qE "^$CONDA_ENV[[:space:]]"; then
    conda create -y -n "$CONDA_ENV" python=3.11 pip
fi
activate_env
export PIP_CACHE_DIR=$PROJ/.pip_cache
pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e "third_party/TRIDENT[patch-encoders,slide-encoders,czi]"
pip install idc-index "huggingface_hub[hf_xet]" pandas pyarrow scikit-learn h5py pyyaml
pip freeze > envs/wsi_repr.freeze.txt
rm -rf "$PIP_CACHE_DIR"
python -I scripts/env_check.py
