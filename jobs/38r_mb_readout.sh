#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 24:00
#BSUB -J crc_mbR
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbR.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbR.err
# METHOD_BENCHMARK_PROTOCOL.md main ridge and slide-FM readout.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/method_benchmark.py readout > idea-stage/MB_READOUT.txt 2>&1; echo "readout exit $?"
