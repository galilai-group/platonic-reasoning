# wearable-img: data/domains/wearable windows drawn as line plots (scripts/wearable_images.py), for the VLM
comparison only.

val/test: the rows of data/domains/wearable with `path` = the PNG of the window; same `captions` and other columns.
Drawn: what ssl-wearables reads, i.e. the 30-s window of x, y, z wrist acceleration (g) at 30 Hz, three stacked
panels over time (0-30 s), y range +-2 g (wider only if the window exceeds it). No title, participant, time of day
or annotation. 1000 x 600 px (100 dpi).
