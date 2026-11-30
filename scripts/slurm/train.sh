#!/bin/bash
# One train.py run through stable-pretraining's Manager; every argument goes to train.py.
#   sbatch $SLURM_GPU [-J <name>] [--gres=gpu:<n> --ntasks-per-node=<n> --mem=...] scripts/slurm/train.sh <train.py args>
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=runs/logs/%x-%j.out
set -euo pipefail
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
# ranks load their data before the Manager, so wait longer than 60 s for rank 0's run folder
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPT_RANK_HANDOFF_TIMEOUT_S=1800 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
srun "${PY:-python}" train.py --workers "${WORKERS:-20}" "$@"
