#!/bin/bash
#BSUB -q compbio
#BSUB -n 8
#BSUB -R "rusage[mem=90000] span[hosts=1]"
#BSUB -W 12:00
#BSUB -J crc_pfit[1-5]
#BSUB -o /path/to/crc_wsi_repr/logs/%J_%I.proto_fit.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J_%I.proto_fit.err
# PROTOTYPE_MAIN_PROTOCOL.md: codebooks and per-patient prototype features for one FM per array element. No task label.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
set -e
ENCS=(uni_v2 conch_v1 conch_v15 virchow2 gigapath)
ENC=${ENCS[$((LSB_JOBINDEX-1))]}
python idea-stage/prototype_main.py fit "$ENC" > "idea-stage/PROTO_FIT_${ENC}.txt" 2>&1
python idea-stage/prototype_main.py features "$ENC" >> "idea-stage/PROTO_FIT_${ENC}.txt" 2>&1
echo "exit 0"
