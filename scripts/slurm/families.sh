#!/bin/bash
# Flickr30k test R@1 of text JEPAs against every cached image family (prh-proof evaluate.py align).
#   sbatch $SLURM_GPU scripts/slurm/families.sh <name>=<absolute checkpoint path> ...
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=runs/logs/%x-%j.out
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
out=$(pwd)/runs/results/families; mkdir -p $out
cd "$(${PY:-python} -c 'import platonic; print(platonic.PRH_PROOF)')"
for spec in "$@"; do
  name=${spec%%=*} ckpt=${spec#*=}
  [ -d runs/ref/all_views-$name ] || ${PY:-python} evaluate.py embed $ckpt runs/ref/all_views-$name --pairs flickr-all
  for fam in dinov2 dinov2-l dinov2-g dinov3-l dinov3-h mae-h ijepa-h; do
    echo "$name $fam $(${PY:-python} evaluate.py align runs/ref/flickr_${fam}_all runs/ref/all_views-$name --last | tail -1)"
  done
done | tee $out/families.txt
