#!/bin/bash
# One GPU job running scripts/vlm_finetune.py once per quoted argument string.
#   [DEP=<job id>] [DEPTYPE=afterany|afterok] [TIME=8:00:00] [SLURM_LOW="<sbatch options>"] \
#       scripts/slurm/vlmft_submit.sh <job name> <venv: venv-peft | venv-llm> "<scripts/vlm_finetune.py args>" ...
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
name=$1 venv=$2; shift 2
cmd='cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PATH=${JAVA_HOME:+$JAVA_HOME/bin:}$PATH LD_LIBRARY_PATH=${CUDA_LIBS:+$CUDA_LIBS:}$LD_LIBRARY_PATH'
for args in "$@"; do cmd+="; runs/$venv/bin/python -m scripts.vlm_finetune $args"; done
echo "$cmd" >&2
sbatch --parsable --requeue --open-mode=append ${DEP:+--dependency=${DEPTYPE:-afterany}:$DEP} $SLURM_LOW --gres=gpu:1 \
  --cpus-per-task=16 --mem=200G -J "$name" --time=${TIME:-8:00:00} -o runs/logs/%x-%j.out -e runs/logs/%x-%j.out --wrap "$cmd"
