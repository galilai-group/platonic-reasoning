#!/bin/bash
# Jobs for the levels of a domain after its final views JEPA (job J), in the stages of domain_levels.sh. Archive the
# domain's earlier level files first, since domain_levels.sh skips captioned tags.
#   scripts/slurm/levels_chain.sh <domain> <tab> <wikigen views name, e.g. eeg-pvs-captionx4> <final JEPA job id>
set -euo pipefail
d=$1 t=$2 v=$3 J=$4
R=${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
cd $R
run() {  # run <name> <deps> <stage env> <slurm args...>
  local name=$1 dep=$2 env=$3; shift 3
  sbatch --parsable --requeue -d "$dep" -J "$name" -o runs/logs/%x-%j.out "$@" --wrap "cd $R; export HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 $env; M=\$(ls \$(cat runs/.slurm_index/$J)/checkpoints/epoch=29-*.ckpt | head -1); \
echo JEPA \$M; bash scripts/slurm/domain_levels.sh $d $t \$M"
}
CPU=($SLURM_CPU --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=24:00:00)
tp=$(sbatch --parsable -d afterok:$J $SLURM_CPU --gres=gpu:0 --cpus-per-task=4 --mem=32G --time=1:00:00 \
  -J views-textpool-$d -o runs/logs/%x-%j.out --wrap "cd $R; ${PY:-python} -m scripts.views_textpool $d $v $d-views")
rot=$(run views-rot-$d afterok:$J:$tp STAGE=rot $SLURM_LOW --gres=gpu:1 --cpus-per-task=16 --mem=200G --time=24:00:00)
zp=()
for s in 734796314 576165995 2197670066; do zp+=("$(run views-zp-$d-s$s afterok:$rot "STAGE=zp SEED=$s" "${CPU[@]}")"); done
deps=$(IFS=:; echo "${zp[*]}")
zpk=()
for k in 10 30 100 300 1000; do for w in 1 10 100; do
  zpk+=("$(run views-zpk-$d-k${k}w$w afterok:$deps "STAGE=zpk K=$k W=$w" "${CPU[@]}")")
done; done
fin=$(run views-levels-$d afterany:$(IFS=:; echo "${zpk[*]}") STAGE= "${CPU[@]/24:00:00/48:00:00}")
echo "$d levels chain: textpool $tp, rot $rot, zp ${zp[*]}, zpk ${zpk[0]}..${zpk[-1]}, final $fin"
