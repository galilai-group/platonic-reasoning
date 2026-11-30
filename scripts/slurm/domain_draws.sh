#!/bin/bash
# Our levels (rotation and anchored alignment) on another draw of the k pairs, captioned on val and test.
#   sbatch $SLURM_CPU --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=24:00:00 --requeue \
#       -o runs/logs/%x-%j.out scripts/slurm/domain_draws.sh <domain> <tab> <final views JEPA> <draw> <w> [k ...]
set -uo pipefail
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16
ckpt() { python -m platonic.runs ckpt "$1" 2>/dev/null || echo "$1"; }  # runs.csv name or path
d=$1 t=$2 M=$(ckpt "$3") D=$4 W=$5
shift 5
R=runs/domains/$d TD=$d-views
cap() { grep -q " map=$3 " $R/captions.txt 2>/dev/null || python -m platonic.domain caption $d retrieve=$M $1 1 $3 "" $2; }
both() { cap $1 val val-$2; cap $1 test $2; }
seed=$(python -c "from platonic.levels import zp_seed; print(zp_seed('$d'))")
for k in ${*:-10 30 100 300}; do
    both fit:$d-train:$k:$D demo-$t-k$k-d$D
    m=$R/map-zpV-views+k${k}d${D}w$W-wp-s$seed.pt
    [ -f $m ] || runs/pairfree_venv/bin/python -m platonic.domain zeropair $d zpV-views+k${k}d${D}w$W=$M $TD 20000 $seed
    both $m $t-zpk-views-ret-k${k}d${D}w$W
done
echo "draws of $d (d=$D, w=$W) done"
