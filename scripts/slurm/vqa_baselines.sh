#!/bin/bash
# VQAv2 readers with no image-text model (scripts/vqa.py): the question alone, the nearest caption, or ours.
#   sbatch $SLURM_GPU -J vqa-readers scripts/slurm/vqa_baselines.sh
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --output=runs/logs/%x-%j.out
set -e
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
. scripts/slurm/judge.sh
M=${PY:-python} O=runs/vqa KS="10 1000"
$M -m scripts.vqa prompts none
$M -m scripts.vqa prompts nn $KS
$M -m scripts.vqa prompts caption $KS
CUDA_VISIBLE_DEVICES=0 $P scripts/llm_answer_hf.py $O/prompts-none-k0.json=$O/answers-none-k0.json
answer 1024 $O/prompts-none-k0.json $(for k in $KS; do echo $O/prompts-nn-k$k.json $O/prompts-caption-k$k.json; done)
$M -m scripts.vqa score_llm none
$M -m scripts.vqa score_llm none@gptoss 0
for kind in nn caption; do $M -m scripts.vqa score_llm $kind@gptoss $KS; done
$M -m scripts.vqa table
