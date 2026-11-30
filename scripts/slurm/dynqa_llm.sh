#!/bin/bash
# scripts/dynqa.py: the gpt-oss-120b readers (none, topk, rand5) at 10 pairs over three draws, judged, then the table.
#   sbatch $SLURM_GPU -J dynqa-readers scripts/slurm/dynqa_llm.sh
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --output=runs/logs/%x-%j.out
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
. scripts/slurm/judge.sh
M=${PY:-python} R=runs/dynqa
[ -f $R/prompts-none-k0.json ] || $M -m scripts.dynqa prompts none || exit 1
for kind in topk rand5; do [ -f $R/prompts-$kind-k10d2.json ] || $M -m scripts.dynqa prompts $kind 10 10:1 10:2 || exit 1; done
answer --full 2048 $R/prompts-*.json
$M -m scripts.dynqa judge
judge $R/judge/*.json
$M -m scripts.dynqa table
