#!/bin/bash
# Blind open-QA decoder of one domain (scripts/openqa.py), trained on text only.
#   sbatch $SLURM_GPU scripts/slurm/openqa_decoder.sh <domain> <text JEPA: runs.csv name or checkpoint> <epoch size> <epochs>
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/%x-%j.out
set -e
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPT_RANK_HANDOFF_TIMEOUT_S=1800
d=$1; jepa=$2; es=$3; ep=$4; O=data/openqa_blind/$d
[ -f $O/textqa.parquet ] || ${PY:-python} -m scripts.openqa collect $d
[ -f $O/textqa-feats-oqa.pt ] || ${PY:-python} -m scripts.vqa feats oqa $jepa $O/textqa-texts.parquet
srun ${PY:-python} train.py --workers 16 --modality text --objective decode --lm Qwen/Qwen3-8B-Base --freeze-embeddings --noise 2 --lr 1e-5 \
  --batch-size 16 --val-every 2 --cache-dir runs --features $O/textqa-feats-oqa.pt --data qa:$O/textqa.parquet --epoch-size $es --epochs $ep
