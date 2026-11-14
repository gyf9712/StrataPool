#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=40000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_mbr
#BSUB -o /path/to/crc_wsi_repr/logs/%J.%I.mbr.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.%I.mbr.err
# METHOD_BENCHMARK_PROTOCOL.md check 3: ridge arms and slide FMs with shuffled labels (dry run).
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python idea-stage/method_benchmark.py milshuffle > idea-stage/MB_SHUFFLE_MIL_SUMMARY.txt 2>&1; echo "mil shuffle summary exit $?"
python idea-stage/method_benchmark.py readout --shuffle > idea-stage/MB_SHUFFLE_READOUT.txt 2>&1; echo "readout shuffle exit $?"
