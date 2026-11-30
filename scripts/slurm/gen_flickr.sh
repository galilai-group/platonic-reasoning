#!/bin/bash
# Array job: task t rewrites shard t % 8 of the Flickr training captions with the (t / 8)-th prompt.
#   sbatch --array=0-<8P-1> scripts/slurm/gen_flickr.sh <prompt> ...
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=runs/logs/%x-%A_%a.out
set -euo pipefail
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PROMPTS=("$@")
"${VIEWS_PYTHON:-python}" -m platonic.generate "${PROMPTS[$((SLURM_ARRAY_TASK_ID / 8))]}" $((SLURM_ARRAY_TASK_ID % 8)) 8
