#!/bin/bash
# Download and extract the NIH ChestX-ray14 image zips (no label CSVs) from an HF mirror. CPU job.
set -euo pipefail
RAW=$(cd "$(dirname "$0")/../../../.." && pwd)/runs/domains_raw/cxr/nih
mkdir -p $RAW/zips $RAW/extracted
cd $RAW
one() {
  i=$1; z=$RAW/zips/images_$i.zip
  [ -f $RAW/zips/images_$i.done ] && return 0
  curl -sSL --retry 5 -o $z "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/images/images_$i.zip"
  python -I -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None; z.extractall(sys.argv[2]); print(sys.argv[1], len(z.namelist()))" $z $RAW/extracted
  rm -f $z; touch $RAW/zips/images_$i.done
}
export -f one; export RAW
printf "%03d\n" $(seq 1 12) | xargs -P 4 -I{} bash -c 'one {}'
find $RAW/extracted -name "*.png" | wc -l
