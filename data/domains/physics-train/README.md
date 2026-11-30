# physics-train: 8,400 training pairs of the physics domain (the pool with its descriptions)

Every window of `data/domains/physics/images.parquet` (half B of The Well's training trajectories, 1,200 per system),
same order, with `captions` = the 4 templates filled from that window's own stored parameters (exactly as val/test:
`platonic.modalities.physics.describe(params, k, k % 3)`, k = 0..3), `params` (JSON) and `id`. Only fits maps (`fit:physics-train:<k>`
= the first k rows after `sample(frac=1, random_state=0)`); never a test or validation row.

Built by `python -I data/domains/physics/scripts/build.py train` (on a CPU). Checks (asserted):
8,400 rows from 3,071 trajectories; 0 trajectories in val/test (by (file, index)) and 0 fingerprint frames shared with
val/test; `physics_scores` on all 33,600 captions against their params: system 1.0 and every parameter 1.0.
Caveat: the text corpus (`physics/text.parquet`, half A) and these captions share parameter sets and templates, so
many caption strings also occur in the corpus; the windows themselves never do.
