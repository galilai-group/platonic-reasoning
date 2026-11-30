#!/bin/bash
# Blind open questions about simulations, written by gpt-oss-120b (scripts/openqa.py).
#   sbatch $SLURM_GPU --gres=gpu:1 --cpus-per-task=32 --mem=400G --time=24:00:00 -J oqab-gen -o runs/logs/%x-%j.out scripts/slurm/openqa_gen.sh
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
M=${PY:-python}; PY=runs/venv-vllm/bin/python
O=runs/openqa_blind
A="--model openai/gpt-oss-120b --max-tokens 2048 --full"
[ -f $O/physics/gen-train.json ] || $M -m scripts.openqa gen physics || exit 1
$PY scripts/llm_answer.py --pairs $O/physics/gen-eval.json=$O/physics/gen-eval-out.json $O/physics/gen-train.json=$O/physics/gen-train-out.json $A || exit 1
$M -m scripts.openqa collect physics || exit 1
echo done
