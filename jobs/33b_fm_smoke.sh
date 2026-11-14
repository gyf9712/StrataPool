#!/bin/bash
#BSUB -q gpu_interactive
#BSUB -n 9
#BSUB -gpu "num=1/host:mode=shared:mps=no:gmem=24000"
#BSUB -R "rusage[mem=6000] span[hosts=1]"
#BSUB -W 6:00
#BSUB -J crc_fms
#BSUB -o /path/to/crc_wsi_repr/logs/%J.fms.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.fms.err
# Two slides per cohort through every encoder, for FM_BENCHMARK_PROTOCOL.md. No task result.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
python idea-stage/fm_extract.py extract --limit 2 > idea-stage/FM_SMOKE.txt 2>&1
echo "extract exit $?"
python idea-stage/fm_extract.py check --limit 2 >> idea-stage/FM_SMOKE.txt 2>&1
echo "check exit $?"
