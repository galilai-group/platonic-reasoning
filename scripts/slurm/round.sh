#!/bin/bash
# One bootstrapping round: neighbours certified on 1,000 training pairs train the next text JEPA.
#   bash scripts/slurm/round.sh <name> <checkpoint> <r> <K> [sbatch options for training]
set -euo pipefail
name=$1 ckpt=$2 r=$3 K=$4; shift 4
emb=$(sbatch --parsable -J views-emb-$name $SLURM_GPU --gres=gpu:1 --cpus-per-task=8 \
  --mem=64G --time=01:00:00 --output=runs/logs/%x-%j.out \
  --wrap "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; python -m scripts.embed runs/emb $name=$ckpt && OMP_NUM_THREADS=8 python -m platonic.discover knn $name $r $K train1000")
sbatch --dependency=afterok:$emb -J views-knn-$name-$r-$K-t1k "$@" scripts/slurm/train.sh --modality text --good-views \
  --data lists:runs/lists/knn-$name-$r-$K-train1000.pt --epoch-size 29000 --cache-dir runs
