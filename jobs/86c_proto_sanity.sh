#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=90000] span[hosts=1]"
#BSUB -W 8:00
#BSUB -J crc_psan
#BSUB -o /path/to/crc_wsi_repr/logs/%J.proto_sanity.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.proto_sanity.err
# PROTOTYPE_MAIN_PROTOCOL.md: shuffled-label sanity run (labels permuted within site, repeat 0). No real score.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/prototype_main.py sanity > idea-stage/PROTO_SANITY.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
