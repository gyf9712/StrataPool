#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=20000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_pxy
#BSUB -o /path/to/crc_wsi_repr/logs/%J.proto_coords.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.proto_coords.err
# PROTOTYPE_MAIN_PROTOCOL.md: coordinates of the capped tile set, checked against the cache. No task label.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
set -e
python idea-stage/prototype_main.py coords tcga > idea-stage/PROTO_COORDS.txt 2>&1
python idea-stage/prototype_main.py coords sr386 >> idea-stage/PROTO_COORDS.txt 2>&1
echo "exit 0"
