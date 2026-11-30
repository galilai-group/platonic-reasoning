#!/bin/bash
# WIT-1024 alignment of text JEPAs read at the mean, first and last token (prh-proof evaluate.py).
#   scripts/slurm/readouts.sh <name>=<absolute checkpoint>...   # e.g. wiki10m-imagine2-e29=$(python -m platonic.runs ckpt wiki10m-b-imagine2)
cd "$(dirname "$0")/../.."  # the repository root
echo "$(date +%H:%M) readouts $(sbatch --parsable -J views-readouts $SLURM_LOW --gres=gpu:1 --cpus-per-task=16 \
      --mem=128G --time=6:00:00 --output=runs/logs/%x-%j.out --wrap "set -eu; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
      out=$PWD/runs/results/readouts; mkdir -p \$out; cd $(${PY:-python} -c 'import platonic; print(platonic.PRH_PROOF)')
      for spec in $*; do n=\${spec%%=*}
        for p in mean first last; do
          python evaluate.py wit-embed \${spec#*=} --name text-views-\$n-\$p --pool \$p > /dev/null
          python evaluate.py wit dinov2:text-views-\$n-\$p dinov2-g:text-views-\$n-\$p
        done > \$out/\$n.txt
      done"): $*"
