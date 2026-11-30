#!/bin/bash
# Platonic View Search in a domain: each generic pvs-* prompt and bad views train a BERT-S JEPA, scored on validation.
#   scripts/slurm/pvs_domain.sh queue <workers> <views domain>...   # generation queue
#   scripts/slurm/pvs_domain.sh chain <views domain> <eval domain>  # combine, train, score
cd "$(dirname "$0")/../.."
CANDIDATES="pvs-imagine pvs-paraphrase pvs-literal pvs-report pvs-caption"
case $1 in
  queue)
    w=$2; shift 2
    q=runs/gen_queue_pvs.txt
    for d in "$@"; do for p in $CANDIDATES; do echo "$p 0 $d"; done; done >> $q
    for i in $(seq "$w"); do
      sbatch --parsable -J views-genworker-pvs $SLURM_LOW --gres=gpu:1 --cpus-per-task=8 --mem=64G \
        --time=12:00:00 scripts/slurm/gen_node.sh $q
    done | tr '\n' ' ' | sed "s/^/$(date +%H:%M) pvs generation ($(wc -l < $q) blocks in $q): workers /"; echo ;;
  chain)
    d=$2 e=$3
    for p in $CANDIDATES; do (
      until [ -f runs/wikigen/$d-$p/data/train_data/train-00000.parquet ]; do sleep 300; done
      bash scripts/slurm/domain.sh combine $d $p 1
      out=$( [ $p = pvs-imagine ] && bash scripts/slurm/domain.sh train $d $p 1 small 1e-4 1000000 6 pvs \
             || NOBAD=1 bash scripts/slurm/domain.sh train $d $p 1 small 1e-4 1000000 6 pvs )
      echo "$out" >> runs/logs/scale_launch.log
      echo "$out" | while read -r _ name job _; do
        job=${job%:}; tag=${name#$d-small-pvs-}; tag=${tag%x1}
        ev=$(sbatch --parsable -J views-pvs-eval-$d $SLURM_LOW --gres=gpu:1 --cpus-per-task=16 --mem=128G \
          --time=3:00:00 --dependency=afterok:$job -o runs/logs/%x-%j.out --wrap "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
          c=\$(ls \$(cat runs/.slurm_index/$job)/checkpoints/epoch=5-*.ckpt | head -1)
          python -m platonic.domain reward $e pvs-$d-$tag=\$c; python -m platonic.domain align $e pvs-$d-$tag=\$c")
        echo "$(date +%H:%M) pvs-eval $d $tag $ev: platonic/domain.py reward/align $e (after $job)" >> runs/logs/scale_launch.log
      done ) &
    done
    wait ;;
esac
