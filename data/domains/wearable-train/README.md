# wearable-train: 81,750 pairs, for the pairs curve and the VLM fine-tunes only

These are the pool windows with their own captions. Never use them as val or test.

`val.parquet` has 81,750 rows with columns `path`, `captions` (list of one caption), `pid`, `start`, `annotation` and
`label`. Each row is one window of a half-B participant of `data/domains/wearable/images.parquet`, with the same
absolute `.npy` path and in the same order. `captions` holds that window's own Capture-24 annotation, captioned as in
the wearable domain (`platonic.modalities.wearable.caption`). The class distribution is natural: sleep 38%, sitting 35%, sports 0.5%,
manual work 0.3%.

The 41 half-B participants are disjoint from those of text (half A), val and test (asserted in
`data/domains/wearable/scripts/build.py`). Use the rows through `fit:wearable-train:<k>`: the first
k after a seed-0 shuffle. The anchor features of every row, in that order, are cached in
`runs/domains/wearable/fit-wearable-train-OxWearables_ssl-wearables_harnet30.pt`.
