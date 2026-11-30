#!/bin/bash
# scripts/dynqa.py: a slot decoder and its controls at 10 pairs over three draws, judged, then the table.
#   sbatch $SLURM_GPU -J dynqa-eval scripts/slurm/dynqa_eval.sh <decoder: runs.csv name or checkpoint> <name>   # dynqa-dec-slotn3 slotn3
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/%x-%j.out
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
. scripts/slurm/judge.sh
M=${PY:-python} R=runs/dynqa
CUDA_VISIBLE_DEVICES=0 $M -m scripts.dynqa ours $2 $1 jepa-physics 10 || exit 1
$M -m scripts.dynqa judge
judge $R/judge/*.json
$M -m scripts.dynqa table
