#!/bin/bash
#BSUB -q compbio
#BSUB -n 2
#BSUB -R "rusage[mem=32000] span[hosts=1]"
#BSUB -W 4:00
#BSUB -J crc_rna_task
#BSUB -o /path/to/crc_wsi_repr/logs/%J.crc_rna_task.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.crc_rna_task.err
# TCGA RNA-guided tissue representations (idea-stage/RNA_TRANSFER_PROTOCOL.md). Summaries only.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /path/to/crc_wsi_repr
python idea-stage/rna_tasklevel.py > idea-stage/RNA_TASKLEVEL.txt 2>&1; rc=$?; echo "exit $rc"; exit $rc
