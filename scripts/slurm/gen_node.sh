#!/bin/bash
# One node rewriting queued Wikipedia blocks (platonic/generate.py wiki), one worker per GPU, claims by lock directory.
#   sbatch scripts/slurm/gen_node.sh <queue file>
#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=800G
#SBATCH --time=24:00:00
#SBATCH --output=runs/logs/%x-%j.out
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VIEWS_ENGINE=vllm
locks=$PWD/runs/wikigen/locks; mkdir -p $locks
for o in $locks/*/owner; do  # release claims of jobs no longer running
  [ -f "$o" ] || continue; j=$(cat "$o")  # a non-numeric owner holds its block on purpose
  [[ $j =~ ^[0-9]+$ ]] && { [ "$j" = "$SLURM_JOB_ID" ] || ! squeue -j "$j" -h -t RUNNING 2>/dev/null | grep -q .; } && rm -r "${o:?}" && rmdir "${o%/owner}"
done
worker() {  # until a pass over the queue claims nothing
  for pass in $(seq 50); do
  claimed=0
  while read -r prompt block n; do
    dir=$prompt; [[ ${n:-0} =~ ^[0-9]+$ ]] || dir=$n-$prompt  # a domain's rewrites
    [ -f "runs/wikigen/$dir/data/train_data/train-$(printf %05d "$block").parquet" ] && continue
    mkdir "$locks/$dir-$block" 2>/dev/null || continue
    echo "$SLURM_JOB_ID" > "$locks/$dir-$block/owner"; claimed=1
    echo "gpu $1: $prompt $block"
    # the queue is this loop's stdin
    CUDA_VISIBLE_DEVICES=$1 runs/venv-vllm/bin/python -m platonic.generate wiki "$prompt" "$block" "${n:-10000000}" < /dev/null \
      > "runs/logs/gen-node-$dir-$block.log" 2>&1 || { echo "gpu $1: $prompt $block failed"; rm -r "${locks:?}/${dir:?}-${block:?}"; }
  done < "$2"
  [ $claimed = 1 ] || break
  done
}
for g in $(seq 0 $(( ${SLURM_GPUS_ON_NODE:-8} - 1 ))); do worker $g "$1" & done
wait
