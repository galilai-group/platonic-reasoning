#!/bin/bash
# Rescore every PVS candidate of a domain (platonic/domain.py reward and stability).
#   scripts/slurm/pvs_stability.sh <views domain> <eval domain>
cd "$(dirname "$0")/../.."
d=$1 e=$2
specs=$(grep -E " $d-small-pvs-[a-z0-9-]+ [0-9]+:" runs/logs/scale_launch.log | awk '{print $2, $3}' | tr -d ':' | sort -u |
  while read -r name job; do tag=${name#$d-small-pvs-}; tag=${tag%x1}
    c=$(ls $(cat runs/.slurm_index/$job)/checkpoints/epoch=5-*.ckpt 2>/dev/null | head -1)
    [ -n "$c" ] && echo "pvs-$d-$tag=$c"; done | tr '\n' ' ')
echo "$d: $specs"
sbatch --parsable -J views-pvs-stability-$d $SLURM_LOW --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=3:00:00 \
  -o runs/logs/%x-%j.out --wrap "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; python -m platonic.domain reward $e $specs; python -m platonic.domain stability $e $specs"
