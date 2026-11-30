# coco-caps-unpaired: the text pool of the zero-pair COCO captioner

One caption (seeded draw) of every COCO training image of [`coco-train`](../coco-train/README.md) that is not among the
20,000 pool images of `coco-karpathy` (`domain.pool`, seed 0), so that no image has its own caption on the text side;
Karpathy test images are in neither (68,273 captions, `text.parquet`). `modality.txt`: the modality name the generic
PVS prompts use to write its views. Built by `python -m scripts.coco_unpaired`.
