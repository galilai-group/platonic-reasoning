# coco-views-unpaired: the zero-pair COCO text pool with its Platonic views

The 68,273 texts of [`coco-caps-unpaired`](../coco-caps-unpaired/README.md), each with its four `pvs-imagine` views
(`runs/wikigen/coco-caps-unpaired-pvs-imaginex4`, written by `scripts/slurm/pvs_scale.sh queue` and joined by
`scripts/slurm/domain.sh combine`); `domain.corpus` embeds an item as the mean of its texts. Built by
`python -m scripts.views_textpool coco-caps-unpaired coco-caps-unpaired-pvs-imaginex4 coco-views-unpaired`.
