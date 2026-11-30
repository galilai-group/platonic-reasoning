# physics-imglast: data/domains/physics windows drawn as images (scripts/physics_images.py last), for the VLM comparison only.

val/test: the rows of data/domains/physics with `path` = the PNG of the window (the window's last snapshot, one panel per channel; labels are the field
names and components only, as Walrus gets them); same `captions`, `params`, `id`. RdBu_r centred at 0 for
signed channels (>1% negative values and min < -5% of max |value|), viridis over [min, max] otherwise; at most
1,280 px on the long side (100 dpi).
