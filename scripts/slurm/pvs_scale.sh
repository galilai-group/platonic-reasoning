#!/bin/bash
# Scale the PVS pick of a domain: k samples of its prompt over the whole corpus, then the final JEPA and control.
#   scripts/slurm/pvs_scale.sh queue <workers> <views domain>:<pick>...
#   scripts/slurm/pvs_scale.sh train <views domain> <pick> <k>
cd "$(dirname "$0")/../.."
case $1 in
  queue)
    w=$2; shift 2
    q=runs/gen_queue_pvs_scale.txt
    for dp in "$@"; do
      d=${dp%%:*} p=${dp#*:}
      n=$(OMP_NUM_THREADS=2 python -c "import pyarrow.parquet as pq; print(pq.ParquetFile('data/domains/$d/text.parquet').metadata.num_rows)")
      for s in "" -b -c -d; do for b in $(seq 0 $(((n - 1) / 250000))); do echo "$p$s $b $d"; done; done
    done >> $q
    for i in $(seq "$w"); do
      sbatch --parsable -J views-genworker-pvs $SLURM_LOW --gres=gpu:1 --cpus-per-task=8 --mem=64G \
        --time=12:00:00 scripts/slurm/gen_node.sh $q
    done | tr '\n' ' '; echo ;;
  train)
    d=$2 p=$3 k=$4
    n=$(OMP_NUM_THREADS=2 python -c "import pyarrow.parquet as pq; print(pq.ParquetFile('data/domains/$d/text.parquet').metadata.num_rows)")
    names=$p; for s in -b -c -d; do names="$names $p$s"; done
    ready() { for x in $names; do for b in $(seq 0 $(((n - 1) / 250000))); do
      [ -f $(printf "runs/wikigen/$d-$x/data/train_data/train-%05d.parquet" $b) ] || return 1; done; done; }
    until ready; do sleep 300; done
    bash scripts/slurm/domain.sh combine $d $p $k
    bash scripts/slurm/domain.sh train $d $p $k small 1e-4 1000000 30 final | tee -a runs/logs/scale_launch.log ;;
esac
