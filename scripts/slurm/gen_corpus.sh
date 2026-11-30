#!/bin/bash
# Array job: task t rewrites shard t % N of a platonic/generate.py corpus with the (t / N)-th prompt.
#   sbatch --array=0-<P*N-1>%k scripts/slurm/gen_corpus.sh <corpus> <N> <prompt> ...
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=runs/logs/%x-%A_%a.out
set -euo pipefail
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
corpus=$1 n=$2; shift 2
PROMPTS=("$@")
"${VIEWS_PYTHON:-python}" -m platonic.generate "${PROMPTS[$((SLURM_ARRAY_TASK_ID / n))]}" $((SLURM_ARRAY_TASK_ID % n)) $n "$corpus"
