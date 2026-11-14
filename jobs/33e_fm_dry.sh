#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 48:00
#BSUB -J crc_fmd
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fmd.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fmd.err
# Dry run on UNI2-h for FM_BENCHMARK_PROTOCOL.md: already seen on these tasks, so not blind. The other FMs wait for this.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/fm_benchmark.py dry - > idea-stage/FM_DRY.txt 2>&1; echo "dry exit $?"
