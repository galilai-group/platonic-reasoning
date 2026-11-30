#!/bin/bash
# The 10M-sentence Wikipedia text JEPAs (runs.csv wiki10m-*): baselines, Platonic views, or from pretrained BERT.
#   scripts/slurm/wiki10m_launch.sh baselines | imagine2 | pretrained <arch> <lr> [seed]
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
d=runs/wikigen
ALL=(--modality text --arch base --epoch-size 10000000 --epochs 30 --val-every 2 --lr 2e-4 --clip 1.0 --lamb 0.01
     --max-len 64 --devices 8 --nodes 1 --batch-size 256 --shard-data --cache-dir runs)
NODE=(--nodes=1 --gres=gpu:8 --ntasks-per-node=8 --cpus-per-task=24 --mem=1800G --time=${TIME:-72:00:00})
sub() { local tag=$1 q=$2; shift 2; j=$(sbatch --parsable -J views-$tag $( [ $q = low ] && echo "$SLURM_LOW" || echo "$SLURM_GPU") "${NODE[@]}" scripts/slurm/train.sh "$@"); echo "$tag $j: $*"; }
done_blocks() { ls $d/$1/data/train_data/*.parquet 2>/dev/null | wc -l; }
case $1 in
  baselines)
    sub wiki10m-b-bad-s0 low "${ALL[@]}" --data wikigen-sentences:40
    sub wiki10m-b-ntp-s0 low "${ALL[@]}" --data wikigen-sentences:40 --objective ntp ;;
  imagine2)
    until [ "$(done_blocks wiki-imagine)" -ge 40 ] && [ "$(done_blocks wiki-imagine-b)" -ge 40 ]; do sleep 120; done
    OMP_NUM_THREADS=8 nice -n 10 python -m platonic.generate wikicombine wiki-imagine2 wiki-imagine wiki-imagine-b
    [ "$(done_blocks wiki-imagine2)" -ge 40 ] || exit 1
    sub wiki10m-b-imagine2-s0 gpu "${ALL[@]}" --data wikigen-wiki-imagine2:40 --good-views ;;
  pretrained)  # <arch> <lr> [seed], e.g. large 3e-5
    sub wiki10m-${2:0:1}-imagine2-pre-s${4:-0} gpu "${ALL[@]}" --arch $2 --lr $3 --data wikigen-wiki-imagine2:40 --good-views \
      --pretrained --seed ${4:-0} ;;
esac
