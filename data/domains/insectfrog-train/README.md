# insectfrog-train: 2,270 training pairs for `fit:insectfrog-train:<k>`

`val.parquet`: clips of the TRAIN recordists of `insectfrog` (13-30 per species, median 30; 85 species), same columns as
`data/domains/insectfrog/test.parquet`. Only fits maps (`fit:` = the first k rows after a seed-0 shuffle) and fine-tunes
the omni baselines (`scripts/vlm_finetune.py --domain insectfrog`). Built by `data/domains/insectfrog/scripts/build.py
write`; see `data/domains/insectfrog/README.md`. Anchor features of every row, in the shuffled order:
`runs/domains/insectfrog/fit-insectfrog-train-earthspecies_birdaves-biox-large.pt`.
