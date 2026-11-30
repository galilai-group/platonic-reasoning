# coco-karpathy: the COCO Karpathy test split for the photo captioner

The photo domain of the paper, read by DINOv2 ViT-g/14 (`anchor.txt`); `coco-karpathy-gl` and `coco-karpathy-gl7` read
the same rows with more image encoders.

| File | Content |
|---|---|
| `test.parquet` | 4,700 of the 5,000 images of the Karpathy test split, five captions each (`path`, `captions`) |
| `val.parquet` | the other 300, which choose every setting |
| `images.parquet` | the unlabeled pool: 100,000 COCO train2017 photos drawn at random (seed 0) minus every Karpathy test image (96,264 remain) |
| `text.parquet` | the text corpus: the first 200,000 imagined-photo sentences of [`wiki-photos`](../wiki-photos/README.md) |

Maps are fitted on Flickr30k's training pairs (`fit:flickr-train:<k>`) or COCO's (`fit:coco-train:<k>`), never on
these rows.

## Anchor

`dinov2-g`: DINOv2 ViT-g/14 (timm `vit_giant_patch14_dinov2.lvd142m`, prh-proof's `IMAGE_MODELS` key), trained
self-supervised on images only (LVD-142M).

## Build

Sources: COCO train2017 images (Flickr photos under their authors' Creative Commons licences; COCO terms of use) and
the Karpathy test split of prh-proof (`prh.data.coco5k_pairs`, downloaded by prh-proof's data scripts).

```bash
mkdir -p runs/domains_raw/coco && (cd runs/domains_raw/coco && curl -LO http://images.cocodataset.org/zips/train2017.zip && unzip -q train2017.zip)
python -I data/domains/coco-karpathy/scripts/build.py   # images, val, test, text (after wiki-photos; + the -gl and -gl7 links)
```
