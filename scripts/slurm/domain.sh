#!/bin/bash
# One domain through the Platonic-view pipeline: k seeded samples of a prompt per text, combined, then a text JEPA
# and its bad-view control (GPU=1 submits with $SLURM_GPU, NOBAD=1 skips the control).
#   scripts/slurm/domain.sh views <domain> <prompt> <k> [workers]
#   scripts/slurm/domain.sh combine <domain> <prompt> <k>
#   scripts/slurm/domain.sh train <domain> <prompt> <k> <arch> <lr> <epoch size> <epochs> [<tag> <train.py args>...]
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
d=$2 p=$3 k=$4
names() { for i in $(seq 0 $((k - 1))); do [ "$i" = 0 ] && echo "$p" || echo "$p-$(printf "\\x$(printf %x $((97 + i)))")"; done; }
case $1 in
  views)
    n=$(OMP_NUM_THREADS=2 python -c "import pyarrow.parquet as pq; print(pq.ParquetFile('data/domains/$d/text.parquet').metadata.num_rows)")
    q=runs/gen_queue_$d-$p.txt
    for name in $(names); do for b in $(seq 0 $(((n - 1) / 250000))); do echo "$name $b $d"; done; done > $q
    w=$(for i in $(seq "${5:-$k}"); do sbatch --parsable -J views-genworker-$d $SLURM_LOW --gres=gpu:1 \
      --cpus-per-task=8 --mem=64G --time=12:00:00 scripts/slurm/gen_node.sh $q; done | tr '\n' ' ')
    echo "$(date +%H:%M) $d views $p x$k ($n texts, $(wc -l < $q) blocks): workers $w" ;;
  combine)
    OMP_NUM_THREADS=8 nice -n 10 python -m platonic.generate wikicombine $d-${p}x$k $(names | sed "s/^/$d-/") ;;
  train)
    ALL=(--modality text --arch $5 --lr $6 --epoch-size $7 --epochs $8 --val-every 2 --clip 1.0 --lamb 0.01 --max-len 128
         --devices 1 --nodes 1 --batch-size 256 --cache-dir runs)
    q=($SLURM_LOW); [ -n "${GPU:-}" ] && q=($SLURM_GPU)
    sub() { echo "$(date +%H:%M) $1 $(sbatch --parsable -J views-$1 "${q[@]}" --nodes=1 --gres=gpu:1 \
      --ntasks-per-node=1 --cpus-per-task=16 --mem=128G --time=48:00:00 scripts/slurm/train.sh "${@:2}"): ${*:2}"; }
    files=$(ls runs/wikigen/$d-${p}x$k/data/train_data/*.parquet | wc -l)
    t=${9:+-$9}
    sub $d-$5$t-${p}x$k "${ALL[@]}" "${@:10}" --data wikigen-$d-${p}x$k:$files --good-views
    [ -n "$NOBAD" ] || sub $d-$5$t-bad "${ALL[@]}" "${@:10}" --data wikigen-$d-${p}x$k:$files ;;
esac
