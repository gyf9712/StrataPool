#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_flash
#BSUB -o /path/to/crc_wsi_repr/logs/%J.flash.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.flash.err
#
# The GigaPath slide encoder needs flash-attn, which PyPI ships as source only.
# 2.5.8 is the version pinned by prov-gigapath's environment.yaml. It has no Blackwell
# kernels (see third_party/TRIDENT/trident/slide_encoder_models/load.py), so run on A100/H100.
source /path/to/crc_wsi_repr/jobs/common.sh
set -eo pipefail
activate_env
# No 12.1 toolkit on this cluster; 12.3 is the closest to torch's cu121 and supports GCC 12.
# The compute-node default GCC is too old for torch's headers (needs 9+).
module load gcc/12.2.0 cuda12.3/toolkit/12.3.2
export CUDA_HOME=$(dirname "$(dirname "$(which nvcc)")")
gcc --version | head -1
nvcc --version | grep -i "cuda compiler\|Built"
pip install ninja packaging
# Without MAX_JOBS ninja uses every core on the host and hits the LSF memory limit within minutes.
MAX_JOBS=8 FLASH_ATTENTION_FORCE_BUILD=TRUE pip install --no-build-isolation --no-cache-dir flash-attn==2.5.8
pip freeze > envs/wsi_repr.freeze.txt
# Import without the CUDA toolkit, as later jobs will; they keep gcc/12.2.0 through activate_env.
module unload cuda12.3/toolkit/12.3.2 2>/dev/null || true
python -c "import torch; from flash_attn.flash_attn_interface import flash_attn_func; print('flash_attn import ok', torch.__version__)"
