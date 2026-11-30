#!/bin/bash
# COCO Karpathy captions of the photo captioner; stages table (tab:captioner), curve (rotations on k pairs) and
# zeropair (unpaired maps, after curve). Captioned tags are skipped.
#   sbatch $SLURM_GPU --gres=gpu:1 --cpus-per-task=16 --mem=200G --time=48:00:00 --requeue -o runs/logs/%x-%j.out \
#       scripts/slurm/photo_captions.sh table curve zeropair
set -uo pipefail
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16
Q3=$(python -m platonic.runs ckpt dec-photo-q3B) Q7=$(python -m platonic.runs ckpt dec-photo-q7B)
L7=$(python -m platonic.runs ckpt dec-photo-q7B-bertl) M=$(python -m platonic.runs ckpt wiki10m-b-imagine2)
cap() {  # cap <domain> <decoder> <map> <beam> <test tag> [<val tag>]
  grep -q " map=$5 " runs/domains/$1/captions.txt 2>/dev/null || python -m platonic.domain caption $1 $2 $3 $4 $5 coco-karpathy test
  [ -z "${6:-}" ] || grep -q " map=$6 " runs/domains/$1/captions.txt 2>/dev/null || python -m platonic.domain caption $1 $2 $3 $4 $6 coco-karpathy val
}
both() { cap "$@" "val-${5#coco-}"; }
for stage in "$@"; do case $stage in
  table)
    both coco-karpathy $Q3 fit:flickr-train:29000 3 coco-capsdec-q3B-e1-flickr29000
    both coco-karpathy $Q7 fit:flickr-train:29000 3 coco-capsdec-q7B-e1-flickr29000
    both coco-karpathy-gl $Q7 fit:flickr-train:29000 3 coco-capsdec-q7B-e1-gl-flickr29000
    both coco-karpathy-gl $Q7 fit:flickr-train:29000 3+32 coco-capsdec-q7B-e1-gl-flickr29000-mbr32
    both coco-karpathy-gl $Q7 fit:coco-train:82783 3 coco-capsdec-q7B-e1-gl-coco82783
    both coco-karpathy-gl $Q7 fit:coco-train:82783 3+32 coco-capsdec-q7B-e1-gl-coco82783-mbr32
    for b in 3 3+32 3+128; do
      both coco-karpathy-gl7 $Q7 fit:coco-train:82783 $b coco-capsdec-q7B-e1-gl7-coco82783$([ $b = 3 ] || echo -mbr${b#3+})
    done
    both coco-karpathy-gl7 $L7 fit:coco-train:82783 3+32 coco-capsdecL-q7B-e1-gl7-coco82783-mbr32
    grep -q " map=consensus " runs/domains/coco-karpathy/captions.txt 2>/dev/null || python -m platonic.domain caption coco-karpathy none consensus ;;
  curve)
    for k in 10 30 100 300 1000 3000 10000 30000; do for d in 0 1 2; do
      cap coco-karpathy-gl7 $Q7 fit:coco-train:$k:$d 3+32 curve-q7B-e1-gl7-coco$k-d$d-mbr32 $([ $d = 0 ] && echo val-curve-q7B-e1-gl7-coco$k-d0-mbr32)
    done; done ;;
  zeropair)
    D=runs/domains/coco-karpathy-gl7 WP="runs/pairfree_venv/bin/python -m platonic.domain zeropair coco-karpathy-gl7"
    python -c "from platonic import domain; print(domain.pool('coco-karpathy-gl7').shape, domain.corpus('coco-views-unpaired', '$M').shape)"
    for s in 734796314 576165995 2197670066; do  # prh.pairfree.SEEDS[:3]
      grep -q "] cocoV-B text=coco-views-unpaired seed $s:" $D/zeropair.txt 2>/dev/null || $WP cocoV-B=$M coco-views-unpaired 20000 $s
    done
    seed=$(grep "] cocoV-B text=coco-views-unpaired seed" $D/zeropair.txt | sed 's/.* seed \([0-9]*\): objective \([0-9.]*\).*/\2 \1/' | sort -rn | head -1 | cut -d' ' -f2)
    echo "$seed" > $D/zp_seed.txt
    cap coco-karpathy-gl7 $Q7 $D/map-cocoV-B-wp-s$seed.pt 3+32 coco-zp-q7B-e1-gl7-cocoV-B-wp-s$seed-mbr32 val-zp-q7B-e1-gl7-cocoV-B-wp-s$seed-mbr32
    for k in 10 30 100 300 1000 3000; do for w in 1 10 100; do
      m=$D/map-cocoV-B+k${k}w$w-wp-s$seed.pt
      [ -f $m ] || $WP cocoV-B+k${k}w$w=$M coco-views-unpaired 20000 $seed
      cap coco-karpathy-gl7 $Q7 $m 3+32 coco-zpk-q7B-e1-gl7-k${k}w$w-s$seed-mbr32 val-zpk-q7B-e1-gl7-k${k}w$w-s$seed-mbr32
    done; done ;;
esac; done
