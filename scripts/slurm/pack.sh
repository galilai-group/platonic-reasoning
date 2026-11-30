#!/bin/bash
# Up to 8 VLM fine-tunes (scripts/vlm_finetune.py), one per GPU; task lines: <venv>|<args>[;<more args>].
#   sbatch $SLURM_GPU --nodes=1 --gres=gpu:8 --cpus-per-task=128 --mem=1600G \
#       --time=24:00:00 -o runs/logs/%x-%j.out scripts/slurm/pack.sh <task file>
#   or as an array job (--array=0-<lines - 1> --gres=gpu:1), one line per task
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export PATH=${JAVA_HOME:+$JAVA_HOME/bin:}$PATH
export LD_LIBRARY_PATH=${CUDA_LIBS:+$CUDA_LIBS:}$LD_LIBRARY_PATH
i=0 n=-1
while IFS='|' read -r venv argsets; do
  [[ -z "$venv" || "$venv" == \#* ]] && continue
  n=$((n + 1))
  [[ -n "$SLURM_ARRAY_TASK_ID" && $n != "$SLURM_ARRAY_TASK_ID" ]] && continue
  IFS=';' read -ra parts <<< "$argsets"  # runs of this GPU, in order
  ( for a in "${parts[@]}"; do
      echo "[gpu $i] $venv: $a"
      CUDA_VISIBLE_DEVICES=$i runs/$venv/bin/python -m scripts.vlm_finetune $a
    done ) > runs/logs/pack-$SLURM_JOB_ID-gpu$i.out 2>&1 &
  i=$((i + 1))
done < "$1"
wait
echo "pack done"
