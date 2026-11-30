# Domain `galaxy`: DESI Legacy Surveys galaxy image <-> Gemini description

Galaxy images in the standard domain layout. No image-text pair is used for training: the text corpus and the image
pool come from disjoint halves of the training galaxies, and the validation and test pairs are only used for choosing
and scoring. The splits are disjoint by galaxy id, by file path and by sky position (3 arcsec). Each galaxy has one
caption, written by Gemini 2.0 Flash from the image and from catalogue metadata (see "Caption provenance"); the
captions are long (99 words on average) and templated ("The galaxy presents as a relatively smooth, elliptical...").

## Files (`data/domains/galaxy/`)

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 43,096 | `text` | captions of training half A, one per galaxy, used as text only |
| `images.parquet` | 43,097 | `path` | images of training half B (no captions) |
| `val.parquet` | 300 | `path`, `captions` (list of 1 str), `id` | 300 training galaxies kept out of A and B |
| `test.parquet` | 2,000 | `path`, `captions` (list of 1 str), `id` | 2,000 galaxies of the dataset's own `test` split |
| `modality.txt` | | | `galaxy image from a sky survey` (the words that fill the generic view prompts) |
| `scripts/` | | | `download.sh` (raw data and anchor weights), `build.py` (this folder) |

The build also writes `stats.json` with its counts and checks.

- `id` is the Legacy Surveys DR8 id `<brickid>_<objid>`.
- Paths are absolute, under `runs/domains_raw/galaxy/images/{validation,test}/<id>.png` of the repository root.
- The PNG bytes are written exactly as published: 256 x 256 RGB for all 172,970 galaxies. They are the cropped and
  zoomed colour cutouts (`image_crop`) of DESI Legacy Imaging Surveys DR8 galaxies from the Galaxy Zoo DESI catalogue,
  pixel-identical to the `image` column of `Smith42/galaxies` v2.0 on which the anchor was trained.
- All 172,970 images of both splits are written to disk (about 15 GB); only the 45,397 listed above are used, the rest
  being unused A images and unsampled test images.

## Splits (`scripts/build.py`)

The Hugging Face dataset `Smith42/galaxies_captioned` has only two splits, `validation` (86,499 galaxies) and `test`
(86,471), which are the 1% + 1% held out of `Smith42/galaxies`, whose `train` split (8,474,566) AstroPT was trained on.
No dr8_id repeats within or across the two splits, and no caption is missing or empty.

1. Captions are whitespace-normalised (`' '.join(s.split())`); nothing else is changed.
2. Duplicates: two galaxies count as duplicates when their decoded pixels are identical (md5) or their sky positions
   are within 3 arcsec, using the ra/dec of `metadata.parquet` of `Smith42/galaxies` v2.0 (all 172,970 ids are found
   there). There are no pixel-identical pairs; 4 / 8 / 73 / 483 pairs lie within 1 / 3 / 10 / 30 arcsec, and 6 of the
   8 pairs within 3 arcsec cross the two splits.
3. Test: the `test` split is sorted by dr8_id and 2,000 galaxies are taken with
   `np.sort(np.random.default_rng(0).choice(86471, 2000, replace=False))`.
4. Training galaxies are the `validation` split, sorted by dr8_id and permuted with
   `np.random.default_rng(0).permutation(86499)`. Galaxies duplicating any `test`-split galaxy, sampled or not, are
   dropped (6). The first 300 left, in permutation order, are `val`. The rest, minus duplicates of a val galaxy (none),
   are cut at the middle of the permutation into half A (first 43,096) and half B (last 43,097), and B galaxies
   duplicating an A galaxy are dropped (none).
5. A's captions go to `text.parquet` and B's paths to `images.parquet`. A's images and B's captions stay unused in
   `runs/domains_raw/galaxy/split_manifest.parquet`, which lists every galaxy with its role, md5, ra, dec and caption.
   It is a provenance record and must not be given to training code.

As a result, no dr8_id is shared by two of A, B, val and test, and no path repeats across `images`, `val` and `test`.
No exact caption string is shared between `text.parquet` and the test or validation captions, and no string repeats
within `text.parquet`. Caption length: mean 99.4 words, median 98, range 20 to 214. Only same-object matches
(3 arcsec) are removed, so a test galaxy can still appear inside the frame of a nearby pool galaxy.

## Caption provenance (read before using the text)

The captions come from `scripts/data/caption_galaxies.py` of github.com/Smith42/astroPT:

- Model: `gemini-2.0-flash`.
- Input: the v2.0 image plus the galaxy's catalogue row, which holds Galaxy Zoo DESI vote fractions, photometric and
  spectroscopic redshift, magnitudes, Sersic and Petrosian sizes, stellar mass, SFR, OSSY and HI properties, ra/dec and
  dr8_id.
- Prompt: "Describe this image of a galaxy in detail ... Act like a citizen scientist ... Do not include references to
  the values above, simply use them to roughly guide your description."

The captions therefore carry information that is not in the pixels. They mention redshift in 5.8% of A rows, 7.3% of
test and 7.0% of val; they give sizes in (kilo)parsecs in 2.1% / 1.9% / 1.0% of rows and masses in 1.9% / 1.7% / 1.3%
(A / test / val). Three A rows (no test or val row) mention RA, Dec or declination, and 17 captions in the whole release
do, some quoting coordinates. Two captions in the whole release quote their own dr8_id (one in B and one unsampled test
galaxy, so neither in A, val or test). About 300 captions are written in the first person ("I can see ..."), which is
style, not a refusal. The script hard-codes `split = "validation"`; that the test split was captioned with the same
prompt and model is assumed, not verified. The captions are not filtered.

## Sources and licences

| item | source (pinned revision) | licence |
|---|---|---|
| images + captions | Hugging Face dataset `Smith42/galaxies_captioned` @ `e48b1da21dcf6693b4650fa944c183d4256672b7` (32 parquet files, 15,521,178,266 bytes) | card: CC-BY-SA-4.0. Imagery: DESI Legacy Imaging Surveys DR8, public, with the Legacy Surveys acknowledgement required. Captions: Gemini output, so Google's generative-AI terms may also apply |
| sky positions | `metadata.parquet` of `Smith42/galaxies` branch v2.0 @ `2a68f03547e568d1fd70957f450b3ec254f03d0a` (2.16 GB, 8,689,370 rows) | CC-BY-SA-4.0 (card); upstream Galaxy Zoo DESI catalogue (Walmsley et al. 2023, Zenodo 8360385) |
| anchor weights | `Smith42/astroPT_v2.0` @ `8b7f1ad36098b62720f326f4e76368d23de059ff`, `astropt/095M/ckpt.pt` (1.14 GB, in the Hugging Face cache) | CC-BY-SA-4.0 (card) |
| anchor code | PyPI `astropt==2.0.9`, github.com/Smith42/astroPT | AGPL-3.0-or-later |
| `loralib==0.1.2` | PyPI (imported by `astropt.model`) | MIT |

Both Hugging Face datasets are public and not gated. Citations: Dey et al. 2019 (AJ 157, 168) for the images, Walmsley
et al. 2023 (MNRAS 526, 4768) for the morphology catalogue, Smith et al. 2024 (arXiv 2405.14930) for AstroPT.

## Download and build

From the repository root. The anchor's code lives in an isolated environment, `runs/astropt_venv`, built over the main
environment; `download.sh` uses it to list the globals of the checkpoint, so create it first:

```bash
python -m venv --system-site-packages runs/astropt_venv
runs/astropt_venv/bin/pip install --no-deps astropt==2.0.9 loralib==0.1.2
sbatch $SLURM_CPU --gres=gpu:0 --cpus-per-task=8 --mem=32G --time=6:00:00 \
  -J galaxy-dl -o runs/logs/%x-%j.out data/domains/galaxy/scripts/download.sh
sbatch $SLURM_CPU --gres=gpu:0 --cpus-per-task=8 --mem=48G --time=4:00:00 -J galaxy-build \
  -o runs/logs/%x-%j.out --wrap "python -I data/domains/galaxy/scripts/build.py runs/domains_raw/galaxy data/domains/galaxy"
```

Raw files are in `runs/domains_raw/galaxy/`: `hf/` (dataset snapshot), `meta/metadata.parquet`, `images/` and
`split_manifest.parquet`. Only astropt and loralib are installed in `runs/astropt_venv`; einops, astropy, torchvision
and the rest come from the main environment. On first use, `platonic/modalities/astro.py` appends that environment's
site-packages to the end of `sys.path`, so the main environment's packages keep precedence. Anchor features are
computed and cached by `platonic/domain.py` on first use (`runs/domains/galaxy/anchor-<anchor>.pt`,
`pool-<anchor>-20000.pt`).

## Metric

The domain enters the paper through the Platonic View Search table. Its score is the search's reward: the R@1 over
the distinct texts through one rotation fitted on half of the validation pairs and scored on the other half, averaged
over five random halvings, with mutual 10-NN breaking ties (`python -m platonic.domain reward galaxy ...`);
`python -m platonic.domain align` reports mutual 10-NN, R@1 and R@5 on the test pairs.

## Anchor

The anchor id `Smith42/astroPT_v2.0/astropt/095M` names a Hugging Face repository and the folder of a checkpoint inside
it: AstroPT v2.0 with 95.2M parameters (Smith, Roberts, Angeloudi, Huertas-Company, "AstroPT: Scaling Large Observation
Models for Astronomy", arXiv 2405.14930), revision 8b7f1ad36098b62720f326f4e76368d23de059ff, file
`astropt/095M/ckpt.pt`. Licence: weights CC-BY-SA-4.0 (model card); code: the authors' package astropt 2.0.9
(AGPL-3.0-or-later), installed in `runs/astropt_venv` and not copied into this repository.

It never saw text. It is trained by autoregressive next-patch regression (Huber loss on the next 16 x 16 x 3 patch,
causal mask) on galaxy images only: the train split of `Smith42/galaxies` v2.0, 8,474,566 DESI Legacy Surveys DR8
cutouts (column `image`). There is no caption, no label and no text tower, and it is not initialised from a language or
CLIP model (`init_from` scratch in `astropt/095M/hparams.txt`). The authors' training script monitored the loss on the
`test` split of `Smith42/galaxies` v2.0 without training on it; the test galaxies of this domain come from that split,
so the anchor's validation loss included them as images, never their captions. The authors state that the train split
is random; reading the dr8_ids of 8 of its 1,533 shards found none of this domain's galaxies, but the full train split
(1.2 TB) was not checked. Version 2.0 is used rather than v1 (`Smith42/astroPT`) because v1 was trained on the
uncropped 512 x 512 images, while v2.0 was trained on exactly the 256 x 256 crops of this domain.

`platonic/modalities/astro.py` reads it for any name in `platonic.modalities.astro.MODELS`, through the authors'
`astropt.model.GPT` (12 layers x 768, causal attention), since `transformers` has no AstroPT architecture. The
checkpoint is loaded with `weights_only=True`, allowing only astropt's `ModalityConfig` and `ModalityRegistry` and
numpy's dtype and scalar, the only globals of its pickle. Preprocessing, as on the model card: `np.array(PIL RGB)
.swapaxes(0, 2)`, then `GalaxyImageDataset.process_galaxy`: 256 patches of 16 x 16 x 3, each standardised to zero mean
and unit std, in the authors' spiral order. Readout: astropt's `generate_embeddings(reduction="mean")`, the mean over
the 256 tokens of the residual stream after block `n_layer // 2` (block 6 of 12), with no final layer norm; float32,
768-d. The 015M and 850M checkpoints of the same repository go through the same code. Excluded: the AstroCLIP image
tower (aligned contrastively with another modality), any CLIP model, and AION-Search projections, which are trained to
align with text embeddings.
