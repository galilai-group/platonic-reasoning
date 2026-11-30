#!/bin/bash
# Raw downloads of data/domains/remote_sensing (CPU only, about 3.9 GB).
set -e
R=${PLATONIC_ROOT:-$PWD}/runs/domains_raw/remote_sensing
PY="nice -n 10 env OMP_NUM_THREADS=4 python -I"
mkdir -p $R/{rsicd/gh,rsicd/lfs,nwpu/gh,nwpu/lfs,nwpu/hf_khangtruong,ucm/hf_khangtruong,ucm/ucmerced_landuse,sydney/hf_isaaccorley,skyscript/dataframe}

# RSICD
curl -sL -o $R/rsicd/gh/dataset_rsicd.json https://raw.githubusercontent.com/201528014227051/RSICD_optimal/master/dataset_rsicd.json
curl -sL -o $R/rsicd/lfs/RSICD_images.zip https://media.githubusercontent.com/media/201528014227051/RSICD_optimal/master/RSICD_images.zip

# NWPU-Captions
curl -sL -o $R/nwpu/gh/dataset_nwpu.json https://raw.githubusercontent.com/HaiyanHuang98/NWPU-Captions/main/dataset_nwpu.json
curl -sL -o $R/nwpu/lfs/NWPU_images.tar.gz https://media.githubusercontent.com/media/HaiyanHuang98/NWPU-Captions/main/NWPU_images.tar.gz
# NWPU-RESISC45, for the missing airplane_111.jpg
$PY -c "from huggingface_hub import hf_hub_download as d; d('KhangTruong/NWPU-Caption','02_NWPU_RESISC45.tar',repo_type='dataset',local_dir='$R/nwpu/hf_khangtruong')"

# UCM-Captions, plus UC Merced Land Use for the missing 2100.tif
$PY -c "from huggingface_hub import hf_hub_download as d
for f in ['dataset.json','data/train-00000-of-00001-d69ed5365c27cdcb.parquet']: d('KhangTruong/UCM',f,repo_type='dataset',local_dir='$R/ucm/hf_khangtruong')
d('torchgeo/ucmerced','UCMerced_LandUse.zip',repo_type='dataset',local_dir='$R/ucm/ucmerced_landuse')"

# Sydney-Captions
$PY -c "from huggingface_hub import hf_hub_download as d; d('isaaccorley/Sydney-Captions','Sydney_captions.zip',repo_type='dataset',local_dir='$R/sydney/hf_isaaccorley')"

# SkyScript captions only
B=https://opendatasharing.s3.us-west-2.amazonaws.com/SkyScript/dataframe
curl -sL -o $R/skyscript/dataframe/SkyScript_train_unfiltered_5M.csv $B/SkyScript_train_unfiltered_5M.csv
curl -sL -o $R/skyscript/dataframe/SkyScript_train_unfiltered_5M_language_polished.csv $B/SkyScript_train_unfiltered_5M_language_polished.csv
