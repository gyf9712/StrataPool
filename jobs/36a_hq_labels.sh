#!/bin/bash
#BSUB -q compbio
#BSUB -n 4
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_hql[1-3]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.hql.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.hql.err
# HEAD_QUALITY_PROTOCOL.md: one pass over the tiles per cohort, agreement and block means per label set. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
c=$(echo tcga sr386 cptac | cut -d' ' -f$LSB_JOBINDEX)
python idea-stage/head_quality.py labels $c > idea-stage/HQ_LABELS_$c.txt 2>&1; echo "labels $c exit $?"
