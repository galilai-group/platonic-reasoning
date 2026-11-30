#!/bin/bash
# One GPU job running scripts/vlm_baselines.py on each domain.
#   [DEP=<job id>] scripts/slurm/vlm_submit.sh <job name> <model> <domain>[:hint|:zs|:both] ...
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
name=$1 model=$2; shift 2; cmd='export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PATH=${JAVA_HOME:+$JAVA_HOME/bin:}$PATH'
for spec in "$@"; do d=${spec%%:*}; p=${spec#*:}; [ "$p" = "$spec" ] && p=both
  [ "$p" != hint ] && cmd+="; runs/vlm_venv/bin/python -m scripts.vlm_baselines $d $model"
  [ "$p" != zs ] && cmd+="; runs/vlm_venv/bin/python -m scripts.vlm_baselines $d $model --hint"
done
echo "$cmd" >&2
sbatch ${DEP:+--dependency=afterany:$DEP} -J "$name" $SLURM_LOW --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=8:00:00 --output=runs/logs/%x-%j.out --wrap "$cmd"
