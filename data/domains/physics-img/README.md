# physics-img: data/domains/physics windows drawn as images (scripts/physics_images.py grid), for the VLM comparison only.

val/test: the rows of data/domains/physics with `path` = the PNG of the window (each channel as a row, the window's 4 snapshots t0..t3 as columns, one colour scale per row; labels are the field
names and components only, as Walrus gets them); same `captions`, `params`, `id`. RdBu_r centred at 0 for
signed channels (>1% negative values and min < -5% of max |value|), viridis over [min, max] otherwise; at most
1,280 px on the long side (100 dpi).
