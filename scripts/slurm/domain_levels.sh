#!/bin/bash
# The pairs curve of a domain: zero-pair, anchored and rotation maps, captioned on val and test (done steps skipped).
# DEC=<decoder> decodes instead of retrieving; TD=<text pool> replaces <domain>-views.
#   sbatch $SLURM_LOW --gres=gpu:1 --cpus-per-task=16 --mem=200G --time=24:00:00 --requeue \
#       -o runs/logs/%x-%j.out scripts/slurm/domain_levels.sh <domain> <tab> <domain JEPA: runs.csv name or checkpoint>
#   e.g. eeg eeg <JEPA>; TD=cxr-rex-views: cxr cxr jepa-cxr; DEC=dec-rs: remote_sensing aerial jepa-remote_sensing
set -uo pipefail
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=16
ckpt() { python -m platonic.runs ckpt "$1" 2>/dev/null || echo "$1"; }  # runs.csv name or path
d=$1 t=$2 M=$(ckpt "$3") TD=${TD:-$1-views}
R=runs/domains/$d
if [ -n "${DEC:-}" ]; then READ=$(ckpt "$DEC") BEAM=3+32 HOW=dec SFX=-mbr32; else READ=retrieve=$M BEAM=1 HOW=retrieve SFX=; fi
cap() { grep -q " map=$3 " $R/captions.txt 2>/dev/null || python -m platonic.domain caption $d $READ $1 $BEAM $3 "" $2; }
both() { cap $1 val val-$2; cap $1 test $2; }
# STAGE=rot (GPU), zp (CPU, SEED) or zpk (CPU, K and W) runs one part as its own job; unset runs everything
WP="runs/pairfree_venv/bin/python -m platonic.domain zeropair $d"
case ${STAGE:-} in
  zp) grep -q "] zpV-views text=$TD seed $SEED:" $R/zeropair.txt 2>/dev/null || $WP zpV-views=$M $TD 20000 $SEED; exit ;;
  zpk) seed=$(grep "] zpV-views text=" $R/zeropair.txt | sed 's/.* seed \([0-9]*\): objective \([0-9.]*\).*/\2 \1/' | sort -rn | head -1 | cut -d' ' -f2)
       [ -f $R/map-zpV-views+k${K}w$W-wp-s$seed.pt ] || $WP zpV-views+k${K}w$W=$M $TD 20000 $seed; exit ;;
esac
python -c "from platonic import domain; print(domain.pool('$d').shape, domain.anchor('$d').shape, domain.corpus('$TD', '$M').shape)"  # cache the features
if [ "${STAGE:-}" = rot ]; then
  N=$(python -c "import pandas as pd; print(len(pd.read_parquet('data/domains/$d-train/val.parquet')))")
  for k in 10 30 100 300 1000 3000 10000 $N; do [ "$k" -le "$N" ] && both fit:$d-train:$k demo-$t-k$k$SFX; done
  exit
fi
for s in 734796314 576165995 2197670066; do  # pairfree.SEEDS[:3]
  grep -q "] zpV-views text=$TD seed $s:" $R/zeropair.txt 2>/dev/null || runs/pairfree_venv/bin/python -m platonic.domain zeropair $d zpV-views=$M $TD 20000 $s
done
seed=$(grep "] zpV-views text=" $R/zeropair.txt | sed 's/.* seed \([0-9]*\): objective \([0-9.]*\).*/\2 \1/' | sort -rn | head -1 | cut -d' ' -f2)
echo "$seed" > $R/zp_seed.txt
echo "zero-pair map: objective pick seed $seed"
both $R/map-zpV-views-wp-s$seed.pt $t-zp-views-$HOW$SFX
N=$(python -c "import pandas as pd; print(len(pd.read_parquet('data/domains/$d-train/val.parquet')))")
for k in 10 30 100 300 1000 3000 10000 $N; do [ "$k" -le "$N" ] && both fit:$d-train:$k demo-$t-k$k$SFX; done
for k in 10 30 100 300 1000; do for w in 1 10 100; do
  m=$R/map-zpV-views+k${k}w$w-wp-s$seed.pt
  [ -f $m ] || runs/pairfree_venv/bin/python -m platonic.domain zeropair $d zpV-views+k${k}w$w=$M $TD 20000 $seed
  both $m $t-zpk-views-${HOW:0:3}-k${k}w$w$SFX
done; done
echo "levels of $d done"
