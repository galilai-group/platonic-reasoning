#!/bin/bash
# prh-proof evaluate.py report of text models (WIT-1024 and Flickr R@1) into runs/results/views-<name>.txt.
#   sbatch $SLURM_GPU scripts/slurm/report.sh <name>=<absolute checkpoint path or prh-proof text model> ...
#   sbatch $SLURM_GPU scripts/slurm/report.sh gte=gte-base mpnet=all-mpnet-base-v2
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=runs/logs/%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
out=$(pwd)/runs/results; mkdir -p $out
cd "$(${PY:-python} -c 'import platonic; print(platonic.PRH_PROOF)')"
for spec in "$@"; do
  ${PY:-python} evaluate.py report ${spec#*=} --name views-${spec%%=*} --results $out --cls
  cat $out/views-${spec%%=*}.txt
done
