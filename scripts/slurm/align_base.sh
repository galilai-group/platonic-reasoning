#!/bin/bash
# PRH alignment of language models (scripts/lmeval.py align); POOL=last reads the last token, not the mean.
#   sbatch [--export=ALL,PY=<python>,POOL=last] scripts/slurm/align_base.sh <name>=<HF id> ...
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=runs/logs/%x-%j.out
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} PYTHONUNBUFFERED=1
for spec in "$@"; do
  tag=${spec%%=*}$([ "${POOL:-mean}" = mean ] || echo "-$POOL")
  [ -f "runs/lmeval/$tag-wit.txt" ] || ${PY:-python} -m scripts.lmeval align "${spec#*=}" "${spec%%=*}" "${POOL:-mean}" 2>&1 | grep -E "PRH|Error"
done
