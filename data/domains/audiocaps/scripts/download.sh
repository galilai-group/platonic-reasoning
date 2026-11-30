#!/bin/bash
# Download the AudioCaps parquet mirror (WAV bytes inside).
# Usage: sbatch $SLURM_CPU --cpus-per-task=16 --mem=64G --time=6:00:00 --wrap "bash download.sh"
set -euo pipefail
R=${PLATONIC_ROOT:-$PWD}/runs/domains_raw  # absolute: the script cds to /tmp
A=$R/audio
cd /tmp
export OMP_NUM_THREADS=4 HF_HUB_ENABLE_HF_TRANSFER=0

# about 44 GB
( python -I -c "
from huggingface_hub import snapshot_download
snapshot_download('OpenSound/AudioCaps', repo_type='dataset', local_dir='$A/audiocaps/hf', max_workers=8)
print('audiocaps done')
" ) &

wait
echo ALL DONE
