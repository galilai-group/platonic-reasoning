#!/bin/bash
#SBATCH --gres=gpu:1 --cpus-per-task=16 --mem=200G -t 12:00:00 --requeue --open-mode=append
#SBATCH -o runs/logs/%x-%j.out
# Chest X-ray VLMs: test each model's epoch chosen by CheXbert on validation, then the findings curve.
#   sbatch $SLURM_GPU scripts/slurm/cxr_repick.sh
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export PATH=${JAVA_HOME:+$JAVA_HOME/bin:}$PATH
export LD_LIBRARY_PATH=${CUDA_LIBS:+$CUDA_LIBS:}$LD_LIBRARY_PATH
python -m scripts.cxr_vlm_epochs | tee runs/logs/cxr_vlm_epochs-$SLURM_JOB_ID.txt
grep -E "^(qwen2.5-vl-7b|qwen3.8-27b|gemma-4-31b) " runs/logs/cxr_vlm_epochs-$SLURM_JOB_ID.txt | while read -r m k n best _; do
    v=$([ "$m" = gemma-4-31b ] && echo venv-llm || echo venv-peft)
    runs/$v/bin/python -m scripts.vlm_finetune "$k" "$n" --domain cxr --model "$m" --epoch "$best"
done
python -m scripts.cxr_curve
