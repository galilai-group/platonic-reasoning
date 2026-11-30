# coco-train: pairs that only fit a map

The 82,783 COCO Karpathy training pairs (prh-proof `data/coco_train.parquet`: train2014 images, five captions each;
image files from COCO train2017, same ids), used only to fit the linear map from an anchor's image features to a text
JEPA's space (`fit:coco-train:<k>`). No network is trained on them. Disjoint from the Karpathy test images (val2014).

Build, after the COCO train2017 download of [`coco-karpathy`](../coco-karpathy/README.md):

```bash
python -c "import pandas as pd, platonic; from pathlib import Path; p = pd.read_parquet(platonic.PRH_PROOF / 'data/coco_train.parquet'); d = Path('runs/domains_raw/coco/train2017').resolve(); pd.DataFrame({'path': [str(d / f'{i:012d}.jpg') for i in p.cocoid], 'captions': list(p.sentences)}).to_parquet('data/domains/coco-train/val.parquet', index=False)"
```
