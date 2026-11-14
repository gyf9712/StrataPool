#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 8
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=16000"
#BSUB -R "rusage[mem=12000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_fmh[1-4]
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.fmh.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.fmh.err
# Tissue head per FM for FM_BENCHMARK_PROTOCOL.md. No task label.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
enc=$(echo conch_v1 conch_v15 virchow2 gigapath | cut -d' ' -f$LSB_JOBINDEX)
python idea-stage/fm_extract.py head --enc $enc > idea-stage/FM_HEAD_$enc.txt 2>&1
