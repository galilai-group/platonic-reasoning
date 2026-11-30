#!/bin/bash
# The slot decoder of scripts/dynqa.py (Qwen3-8B-Base reading 13 text-JEPA slots per window), trained on text only.
#   sbatch $SLURM_GPU [--gres=gpu:4 --ntasks-per-node=4] -J views-dynqa-dec scripts/slurm/dynqa_decoder.sh [epoch size] [epochs] [batch]
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/%x-%j.out
set -e
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPT_RANK_HANDOFF_TIMEOUT_S=1800 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=${INIT:-$(${PY:-python} -m platonic.runs ckpt oqab-dec-physics)}  # or INIT=<ckpt>
srun ${PY:-python} train.py --workers 16 --devices ${SLURM_NTASKS_PER_NODE:-1} --modality text --objective decode --lm Qwen/Qwen3-8B-Base --freeze-embeddings --noise ${NOISE:-2} --lr 1e-5 \
  --batch-size ${3:-16} --val-every 2 --cache-dir runs --features data/dynqa/textqa-feats.pt --data qa:data/dynqa/textqa.parquet \
  --epoch-size ${1:-22000} --epochs ${2:-4} --init $INIT
