#!/bin/bash
# The photo captioner's three text-only decoders (runs.csv dec-photo-*); needs wiki10m-b-imagine2 and wiki10m-l-pre.
#   bash scripts/slurm/photo_decoders.sh
set -euo pipefail
cd "${PLATONIC_ROOT:-$PWD}"
B=$(python -m platonic.runs ckpt wiki10m-b-imagine2) L=$(python -m platonic.runs ckpt wiki10m-l-pre)
ALL=(--modality text --objective decode --data flickr+coco --noise 2 --epochs 4 --epoch-size 350000 --clip 1.0 --val-every 2
     --keep-epochs --cache-dir runs)
sub() {  # sub <name> <train.py args>: train, then register epoch 1
  local name=$1; shift
  j=$(sbatch --parsable -J "$name" $SLURM_GPU --mem=200G --time=48:00:00 scripts/slurm/train.sh "${ALL[@]}" "$@")
  sbatch --parsable -J "register-$name" $SLURM_CPU -d afterok:$j --time=0:10:00 -o runs/logs/%x-%j.out \
    --wrap "python -m platonic.runs register $name $j 1" >/dev/null
  echo "$name $j: ${ALL[*]} $*"
}
sub dec-photo-q3B --encoder "$B" --lm Qwen/Qwen2.5-3B --batch-size 64 --lr 2e-5
sub dec-photo-q7B --encoder "$B" --lm Qwen/Qwen2.5-7B --batch-size 32 --lr 1e-5
sub dec-photo-q7B-bertl --encoder "$L" --lm Qwen/Qwen2.5-7B --batch-size 32 --lr 1e-5
