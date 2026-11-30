#!/bin/bash
# Blind open questions about simulations: the in-context readers at 10 pairs over three draws, judged, then the table.
#   sbatch $SLURM_GPU -J oqa-readers scripts/slurm/openqa_llm_judge.sh [kind ...]   # default: none topk:jepa-physics topkgte rand5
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
M=${PY:-python} O=runs/openqa_blind/physics
for kind in ${*:-none topk:jepa-physics topkgte rand5}; do
  if [ "$kind" = none ]; then f=$O/prompts-none-k0.json ks=; else f=$O/prompts-${kind%%:*}-k10d2.json ks="10 10:1 10:2"; fi
  [ -f $f ] || $M -m scripts.openqa prompts physics $kind $ks || exit 1
done
answer --full 2048 $O/prompts-*.json
$M -m scripts.openqa judge physics
judge $O/judge/*.json
$M -m scripts.openqa table all
