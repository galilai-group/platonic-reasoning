#!/bin/bash
# VQA-style questions from COCO training captions (platonic/generate.py vqa), 4 shards on 4 GPUs.
#   sbatch scripts/slurm/gen_vqa.sh
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=runs/logs/%x-%j.out
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VIEWS_ENGINE=vllm
pids=()
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$s runs/venv-vllm/bin/python -m platonic.generate vqa $s 16 file-coco > runs/logs/gen-vqa-shard$s.log 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
ls -la runs/gen-file-coco/vqa/
exit $rc
