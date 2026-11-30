#!/bin/bash
# Raw data of the galaxy domain (CPU job, about 17 GB), from the repository root:
#   sbatch $SLURM_CPU --gres=gpu:0 --cpus-per-task=8 --mem=32G --time=6:00:00 \
#     -J galaxy-dl -o runs/logs/%x-%j.out data/domains/galaxy/scripts/download.sh
# Pinned captions and crops, sky positions (metadata.parquet) and the AstroPT checkpoint (into the HF cache).
set -euo pipefail
R=$PWD/runs/domains_raw/galaxy
mkdir -p $R/hf $R/meta
python -I -c "
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download('Smith42/galaxies_captioned', repo_type='dataset', revision='e48b1da21dcf6693b4650fa944c183d4256672b7',
                  local_dir='$R/hf', max_workers=8)
hf_hub_download('Smith42/galaxies', 'metadata.parquet', repo_type='dataset',
                revision='2a68f03547e568d1fd70957f450b3ec254f03d0a', local_dir='$R/meta')
print(hf_hub_download('Smith42/astroPT_v2.0', 'astropt/095M/ckpt.pt', revision='8b7f1ad36098b62720f326f4e76368d23de059ff'))
"
du -sh $R/hf $R/meta
# globals the checkpoint needs, all allowed by platonic/modalities/astro.py; expected:
# ['astropt.model.ModalityConfig', 'astropt.model.ModalityRegistry', 'numpy.dtype', 'numpy.core.multiarray.scalar']
runs/astropt_venv/bin/python -I -c "
import torch
from huggingface_hub import hf_hub_download
p = hf_hub_download('Smith42/astroPT_v2.0', 'astropt/095M/ckpt.pt', revision='8b7f1ad36098b62720f326f4e76368d23de059ff')
print(torch.serialization.get_unsafe_globals_in_checkpoint(p))
"
