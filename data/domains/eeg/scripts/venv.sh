#!/bin/bash
# Create runs/eeg_venv from the repository root: the base env's packages plus wfdb and braindecode (REVE, CBraMod and
# LaBraM ports). Nothing is installed into the base env.
set -euo pipefail
VENV=$PWD/runs/eeg_venv
[ -d $VENV ] || python -m venv --system-site-packages $VENV
$VENV/bin/pip install -q wfdb==4.3.1
$VENV/bin/pip install -q --no-deps braindecode==2.0.0
$VENV/bin/pip install -q mne mne_bids skorch torchinfo docstring_inheritance
$VENV/bin/pip freeze --path $(ls -d $VENV/lib/python*/site-packages) | tee runs/domains_raw/eeg/eeg_venv_freeze.txt
