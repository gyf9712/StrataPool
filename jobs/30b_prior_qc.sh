#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=8000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_priorq
#BSUB -o /path/to/crc_wsi_repr/logs/%J.priorq.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.priorq.err
# Label-blind checks for PARTITION_PRIOR_PROTOCOL.md item 2: kernels, spectra, shuffled labels. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
python idea-stage/prior_pilot.py qc > idea-stage/PRIOR_QC.txt 2>&1
