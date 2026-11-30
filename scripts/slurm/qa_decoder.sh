#!/bin/bash
# A question-answering decoder trained on text only, from text-JEPA embeddings of its texts.
#   sbatch $SLURM_GPU -J views-dec3-<name> \
#       scripts/slurm/qa_decoder.sh <features.pt> <textqa.parquet> <epoch size> <epochs> [more train.py options]
#   e.g. data/vqa/textqa-feats-platonic.pt data/vqa/textqa-coco.parquet 125000 2
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/%x-%j.out
set -e
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPT_RANK_HANDOFF_TIMEOUT_S=1800 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
feats=$1 table=$2 es=$3 ep=$4; shift 4
srun ${PY:-python} train.py --workers ${WORKERS:-20} --modality text --objective decode --lm ${LM:-Qwen/Qwen3-8B-Base} ${FREEZE---freeze-embeddings} \
  --noise ${NOISE:-2} --lr 1e-5 --batch-size ${BATCH:-16} --val-every 2 --cache-dir runs --features $feats --data qa:$table \
  --epoch-size $es --epochs $ep "$@"
