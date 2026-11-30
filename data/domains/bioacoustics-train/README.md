# bioacoustics-train: 3,597 training pairs for `fit:bioacoustics-train:<k>`

`val.parquet`: iNatSounds clips of the TRAIN recordists (24 per species, 3 species 23; 150 species), with the same
columns as `data/domains/bioacoustics/test.parquet` (`path`, `captions` = the 4 caption templates, `species`, taxonomy,
`id`, `rights_holder`). Only fits maps (`domain.rotation`'s `fit:` = the first k rows after a seed-0 shuffle); its
recordists share nothing with the text, pool, val or test roles of `bioacoustics`. Built by
`data/domains/bioacoustics/scripts/build.py write`; see `data/domains/bioacoustics/README.md`. Anchor features of every
row, in the shuffled order, are cached in `runs/domains/bioacoustics/fit-bioacoustics-train-earthspecies_birdaves-biox-large.pt`.
