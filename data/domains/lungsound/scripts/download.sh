#!/bin/bash
# Raw files of the lungsound domain (CPU job from the repository root, about 3 GB): SPRSound, the OPERA code and
# encoders, and runs/lungsound_venv with the packages OPERA needs beyond the base env.
set -euo pipefail
RAW=$PWD/runs/domains_raw/lungsound; mkdir -p $RAW/opera/ckpt
OPERA_COMMIT=3622310e667afb8aa40169050b4dd45de75946a2
OPERA_REV=d8de4322870b596f0a6ff6ea907b9a6996cd243a
[ -d $RAW/SPRSound ] || git clone -q --depth 1 https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound.git $RAW/SPRSound
echo "SPRSound commit $(git -C $RAW/SPRSound rev-parse HEAD)"
[ -d $RAW/opera/src ] || git clone -q https://github.com/evelyn0414/OPERA.git $RAW/opera/src
git -C $RAW/opera/src checkout -q $OPERA_COMMIT
python -I -c "
from huggingface_hub import HfApi, hf_hub_download
m = HfApi().model_info('evelyn0414/OPERA', revision='$OPERA_REV', files_metadata=True)
for s in m.siblings:
    if s.rfilename.endswith('.ckpt'):
        print(s.rfilename, s.size, s.lfs.sha256 if s.lfs else '')
        hf_hub_download('evelyn0414/OPERA', s.rfilename, revision='$OPERA_REV', local_dir='$RAW/opera/ckpt')
"
sha256sum $RAW/opera/ckpt/*.ckpt
VENV=$PWD/runs/lungsound_venv
[ -d $VENV ] || python -m venv --system-site-packages $VENV
# unpinned, so pip keeps the base env's numpy and torch
$VENV/bin/pip install -q librosa efficientnet_pytorch torchlibrosa seaborn
$VENV/bin/pip freeze --path $(ls -d $VENV/lib/python*/site-packages) > $RAW/lungsound_venv_freeze.txt
cat $RAW/lungsound_venv_freeze.txt
