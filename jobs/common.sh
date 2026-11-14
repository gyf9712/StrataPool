# Sourced by every job. No `set -u`: conda activate hooks reference unset variables.
export PROJ=/path/to/crc_wsi_repr
export CONDA_ENV=wsi_repr
export PYTHONNOUSERSITE=1
export HF_HOME=$HOME/.cache/huggingface
module load conda3/202303
source /hpcf/authorized_apps/rhel8_apps/conda3/202303/install/etc/profile.d/conda.sh
cd "$PROJ"
# flash-attn was built with GCC 12, so it needs a newer libstdc++ at runtime than the system one.
activate_env() { conda activate "$CONDA_ENV"; module load gcc/12.2.0; }
