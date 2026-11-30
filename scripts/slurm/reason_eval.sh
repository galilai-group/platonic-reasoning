#!/bin/bash
# VQAv2 with our text-only decoder (scripts/vqa.py): ours at k pairs, and no-input, nearest-pair and oracle controls.
#   sbatch $SLURM_GPU -J vqa-eval scripts/slurm/reason_eval.sh <name> <decoder> <text encoder> <k ...>
#   e.g. platonic-q3 dec3-vqa-platonic wiki10m-b-imagine2 10 100 1000 3000 10000 82783
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=runs/logs/%x-%j.out
set -e
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16
name=$1 dec=$2 enc=$3; shift 3
${PY:-python} -m scripts.vqa ours $name $dec $enc "$@"
${PY:-python} -m scripts.vqa oracle $name $dec $enc
${PY:-python} -m scripts.vqa table
