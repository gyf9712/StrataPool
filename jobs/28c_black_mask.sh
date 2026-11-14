#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_blackm
#BSUB -o /path/to/crc_wsi_repr/logs/%J.blackm.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.blackm.err
# Tile-level black shares for SR386, then SR386 compartment means without those tiles. The unmasked means are kept for the sensitivity analysis.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
N=data/features/uni2h/external_sr386
[ -f ${N}_raw.npz ] || cp $N.npz ${N}_raw.npz
[ -f idea-stage/EXTERNAL_QC_raw.txt ] || cp idea-stage/EXTERNAL_QC.txt idea-stage/EXTERNAL_QC_raw.txt
python idea-stage/external_black_mask.py > idea-stage/EXTERNAL_BLACK_MASK.txt 2>&1
EXT_COHORTS=sr386 python idea-stage/external_compartments.py > idea-stage/EXTERNAL_QC.txt 2>&1
EXT_QC_ONLY=1 python idea-stage/external_validation.py >> idea-stage/EXTERNAL_QC.txt 2>&1
