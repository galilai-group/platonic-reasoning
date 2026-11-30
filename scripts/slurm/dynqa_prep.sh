#!/bin/bash
# scripts/dynqa.py data: eval (questions, embeddings, Walrus features, VLM tables) or corpus (training questions,
# after `python -m scripts.dynqa corpus`); finished steps are skipped.
#   sbatch $SLURM_GPU [--gres=gpu:4] -J views-dynqa-<stage> scripts/slurm/dynqa_prep.sh <eval|corpus>
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/%x-%j.out
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
V=runs/venv-vllm/bin/python; M=${PY:-python}; R=runs/dynqa; O=data/dynqa
J=jepa-physics  # runs.csv name
A="--model openai/gpt-oss-120b --max-tokens 2048 --full"
set -e
if [ "$1" = eval ]; then
  if [ ! -f $O/corpus-windows.parquet ]; then  # network-bound, in the background
    $M -u -m scripts.dynqa corpus 32 3000 >> runs/logs/views-dynqa-fetch-$SLURM_JOB_ID.out 2>&1 &
    FETCH=$!
  fi
  [ -f $O/test.parquet ] || $M -m scripts.dynqa describe pool val test
  [ -f $R/gen-pairs.json ] || $M -m scripts.dynqa gen eval
  $V scripts/llm_answer.py --pairs $R/gen-eval.json=$R/gen-eval-out.json $R/gen-pairs.json=$R/gen-pairs-out.json $A
  [ -f $O/test-qa.parquet ] || $M -m scripts.dynqa collect eval
  [ -f $R/slots-test.pt ] || $M -m scripts.dynqa textfeats $J pool val test
  $M -m scripts.dynqa walrus
  $M -m scripts.dynqa vlmdata
  $M -m scripts.dynqa vlmtrain
  [ -z "$FETCH" ] || wait $FETCH
  [ -f $O/corpus-windows.parquet ] || { echo "fetch failed"; exit 1; }
else
  [ -f $O/corpus.parquet ] || $M -m scripts.dynqa describe corpus
  [ -f $R/gen-train.json ] || $M -m scripts.dynqa gen train
  n=$(nvidia-smi -L | wc -l)
  if [ ! -f $R/gen-train-out.json ]; then
    $M -m scripts.dynqa shard $n
    for g in $(seq 0 $((n - 1))); do CUDA_VISIBLE_DEVICES=$g $V scripts/llm_answer.py --pairs $R/gen-train-$g.json=$R/gen-train-$g-out.json $A >> runs/logs/dynqa-gen-$SLURM_JOB_ID-g$g.out 2>&1 & done
    wait
    $M -m scripts.dynqa unshard $n
  fi
  [ -f $O/textqa.parquet ] || $M -m scripts.dynqa collect train
  [ -f $O/textqa-feats.pt ] || $M -m scripts.dynqa textfeats $J corpus
fi
echo done
