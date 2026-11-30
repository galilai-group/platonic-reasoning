#!/bin/bash
# A domain's text-only caption decoder (Qwen2.5-3B), registered at epoch 1, then its captions of an eval domain.
#   bash scripts/slurm/domain_decoders.sh <domain JEPA: runs.csv name> <name> <domain text> <epoch size> [<eval domain> <map>]
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
jepa=$(python -m platonic.runs ckpt "$1") || exit 1
name=$2 text=$3 size=$4 eval=$5 map=$6
j=$(sbatch --parsable -J "$name" $SLURM_LOW --mem=200G --time=24:00:00 scripts/slurm/train.sh --modality text \
  --objective decode --encoder "$jepa" --lm Qwen/Qwen2.5-3B --data domaintext-$text --epoch-size $size --epochs 4 \
  --val-every 2 --lr 2e-5 --clip 1.0 --noise 2 --batch-size 64 --keep-epochs --cache-dir runs)
echo "$name $j: decode Qwen2.5-3B on domaintext-$text, encoder $1, noise 2, bs 64 lr 2e-5, $size x 4"
until [ -s runs/.slurm_index/$j ] && ls $(cat runs/.slurm_index/$j)/checkpoints/epoch=1-*.ckpt >/dev/null 2>&1; do sleep 300; done; sleep 120
scancel $j
python -m platonic.runs register "$name" "$j" 1
[ -z "$map" ] && exit 0
sbatch --parsable -J "cap-$name" $SLURM_LOW --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=6:00:00 -o runs/logs/%x-%j.out \
  --wrap "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; python -m platonic.domain caption $eval $(python -m platonic.runs ckpt "$name") $map 3+32 $name-q3B-e1-mbr32"
