# Domain `insectfrog`: a non-bird animal sound (insect, frog, mammal) <-> the species that makes it

Built as [`bioacoustics`](../bioacoustics/README.md) but without birds, on the taxa where omni models are fragile. An
input is a 16 kHz mono WAV clip (the first 20 s) of one recording; its caption names the species (English and
scientific name; two of the four templates add the animal's kind, its order and its family). The domain has 85
species: 43 frogs and toads (Anura), 33 insects (21 Orthoptera: crickets, katydids and bush-crickets, grasshoppers,
mole crickets; 12 cicadas) and 9 mammals (squirrels, chipmunk, pika, coyote, red fox, roe deer). No reptile, bat or
marine species had enough recordists. The text corpus, the pool, the training pairs, val and test come from disjoint
recordists, and no val or test recording with coordinates lies in a 0.01-degree cell (about 1 km) that holds a pool or
training-pair recording.

## Files (`data/domains/insectfrog/`)

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 2,867 | `text`, `species` | captions of recordings by the text recordists (their audio is never downloaded), text only; 3-121 per species |
| `images.parquet` | 3,363 | `path`, `key` | clips of the pool recordists, 16-50 per species, no caption |
| `val.parquet` | 247 | `path`, `captions` (4 str), `species`, `scientific`, `class`, `order`, `family`, `source`, `rights_holder` | 2-3 per species |
| `test.parquet` | 1,612 | same | 10-20 per species (median 20) |
| `species.csv` | 85 | `common`, `scientific`, `class`, `order`, `family`, `genus` | the label space, written by the build and read by `platonic/modalities/insectfrog.py` |
| `prompt.txt` | | | the instruction given to omni models |
| `modality.txt` | | | `animal sound recording` (the words that fill the generic view prompts) |
| `scripts/build.py` | | | steps `meta`, `plan`, `fetch`, `write`, `check` (reuses the helpers of `data/domains/bioacoustics/scripts/build.py`) |

The `check` step also writes `stats.json` with the counts and checks. `data/domains/insectfrog-train/val.parquet` holds
2,270 training pairs (13-30 per species, median 30; training recordists) with the columns of `test.parquet`, which the
pairs curves read through `fit:insectfrog-train:<k>`. `key` is `inat:<iNatSounds audio id>` or
`is459:<InsectSet459 file name>`. Paths point to `runs/domains_raw/insectfrog/clips/<n>.wav` (opaque numbers).

**Audio.** 16-bit PCM WAV, 16 kHz, mono, the first 20 s (3-20 s, median 15.8 s), decoded with PyAV from the source file
(iNatSounds 22.05 kHz WAV; InsectSet459 sources: iNaturalist m4a, mp3 or wav and xeno-canto mp3 or wav at 44.1-48 kHz),
averaged to mono and resampled with `torchaudio.functional.resample`, with no normalisation. The 16 kHz rate removes
everything above 8 kHz for every model alike: many katydids and some crickets sing mostly above 8 kHz (e.g. Roesel's
Bush-cricket, with a peak near 20 kHz, and conehead or meadow katydids), so only the lower part of their song remains,
while frogs, cicadas and field crickets (about 4-5 kHz) are intact. The originals are kept in
`runs/domains_raw/insectfrog/{inat,is459}/audio/`.

## Captions (`scripts/build.py`, `caption`)

The four templates of `bioacoustics`, with the animal's kind given by family (toad: Bufonidae; cricket: Gryllidae,
Trigonidiidae; tree cricket: Oecanthidae; mole cricket: Gryllotalpidae; katydid: Tettigoniidae; grasshopper: Acrididae;
cicada: Cicadidae), else by order (frog: Anura), else by class (mammal):

0. `The sound of a Snowy Tree Cricket (Oecanthus fultoni).`
1. `A Snowy Tree Cricket, Oecanthus fultoni, calling: a tree cricket of the family Oecanthidae.`
2. `Recording of Oecanthus fultoni, the Snowy Tree Cricket.`
3. `A tree cricket calling: Snowy Tree Cricket (Oecanthus fultoni, order Orthoptera, family Oecanthidae).`

English names come from iNatSounds' `common_name` (frogs, mammals) and, for InsectSet459 species, from iNaturalist's
`preferred_common_name` (API with `locale=en`; 336 of its 459 species have one, and unnamed species are excluded),
with iNaturalist's genus, family and order. The corpus is templated (330 distinct strings), so captions are scored by
the species they name, not by n-gram overlap.

## Splits and disjointness

- **Candidates.** iNatSounds (all 232,237 recordings pooled, as in `bioacoustics`) restricted to Amphibia, Mammalia
  and Reptilia, recordings of at least 3 s. The iNatSounds insects are not used, because InsectSet459 (Faiss et al.,
  Zenodo record 18554693, v1.1; 26,297 recordings of 459 Orthoptera and Cicadidae species: 19,057 iNaturalist sounds
  and 7,228 xeno-canto recordings) holds iNaturalist's insect sounds too; the two sources therefore share no taxon and
  no recording. InsectSet459 rows listing another species (`background`) are excluded, and species need an English
  name.
- **Roles by recordist.** Names are normalised (ASCII, lower case, single spaces), so that a person active in both
  sources gets one role (1,164 names occur in both). Each recordist draws a role with numpy `default_rng(0)`: text
  0.10, pool 0.28, train 0.27, test 0.27, val 0.08 (more test and train recordists than in `bioacoustics`, since
  non-bird species have fewer recordists). Caps per (recordist, species) and role: test 2, val 1, train 3, pool 5.
- **Site filter.** Val and test candidates in a 0.01-degree cell holding train or pool audio are dropped (1,359 of
  17,531). Coordinates come from the iNatSounds metadata and, for InsectSet459's iNaturalist observations, from the
  iNaturalist API (19,016 of 19,057); xeno-canto recordings have none here and are not filtered (4% of the audio rows).
  The median distance from a test recording to the nearest train or pool recording is 11.7 km (406 of 1,555 within
  5 km), and to the nearest training pair of the same species 77 km (87 within 5 km).
- **Species.** A species is kept if it has at least 10 test, 2 val, 12 train, 15 pool and 3 text recordings after the
  caps (85 species, all kept). Per species at most 20 test, 3 val, 30 train, 50 pool and 300 text recordings are kept
  (not balanced).
- **Cleaning** (`write`). InsectSet459 rows are planned with 30% spares (durations unknown, dead links). Recordings
  that are undecodable, missing or shorter than 3 s are dropped, as are duplicated recordings (same file bytes: dropped
  if under two species, kept once if under one), then the spares beyond the maxima.
- **Guarantees.** No recordist is shared by two roles (pool 1,373, test 843, text 783, train 1,080, val 158 recordists),
  and no recording, source file or clip bytes are shared across roles; every role holds all 85 species; no clip is
  silent.
- **Anchor exposure.** BirdAVES-biox never trained on iNaturalist audio. InsectSet459's xeno-canto insect recordings
  come from xeno-canto, part of its pretraining audio; whether that crawl included non-bird groups is not stated, so
  the anchor may have heard some of these recordings, never their labels.

## Sources and licences

- **iNatSounds** (Chasmai et al., NeurIPS 2024 Datasets and Benchmarks): the annotations already downloaded by the
  `bioacoustics` build (`runs/domains_raw/bioacoustics/inat/ann/`); the needed members of its audio archives are
  streamed and written to `runs/domains_raw/insectfrog/inat/audio/` (about 141 GB read, 4,787 members written).
  Per-recording licences are CC0, CC-BY or CC-BY-NC(-SA/-ND), as given in the `license` field (see the
  [`bioacoustics` README](../bioacoustics/README.md)).
- **InsectSet459**: the annotation CSV and README of Zenodo record 18554693 (https://zenodo.org/records/18554693) in
  `runs/domains_raw/insectfrog/insectset459/`; the planned source files are downloaded from their `file` links
  (static.inaturalist.org, xeno-canto.org/<id>/download) into `runs/domains_raw/insectfrog/is459/audio/`, and the
  83 GB Zenodo zips are not needed. The recordings carry the licences of their iNaturalist and xeno-canto uploads
  (the `rights_holder` column names the recordist); the Zenodo record gives the terms of the annotations. iNaturalist
  API results are saved as `taxa.csv` and `observations.parquet`.
- `runs/domains_raw/insectfrog/manifest.parquet` records the role, planned role, recordist, coordinates, source URL and
  md5 of every planned recording, text rows included. It is a provenance record and must never be given to training code.

## Download and build

The build needs the iNatSounds annotations and the BirdAVES weights fetched by the `bioacoustics` build (see its
README), and `InsectSet459_Train_Val_Test_Annotation.csv` from the Zenodo record above in
`runs/domains_raw/insectfrog/insectset459/`. From the repository root:

```bash
S=data/domains/insectfrog/scripts/build.py
sbatch $SLURM_CPU -J insectfrog-meta --wrap "python -u -I $S meta"     # iNaturalist API (rate-limited, about 20 min)
python -I $S plan                                                     # metadata only, seconds
sbatch $SLURM_CPU -J insectfrog-fetch --cpus-per-task=8 --wrap "python -u -I $S fetch"
sbatch $SLURM_CPU -J insectfrog-write --cpus-per-task=32 --wrap "python -u -I $S write && python -u -I $S check"
```

The `write` step also writes the training pairs of `data/domains/insectfrog-train/`. The anchor features are computed
and cached by `platonic/domain.py` on first use (`runs/domains/insectfrog/anchor-<anchor>.pt` for the validation then
test rows, `fit-insectfrog-train-<anchor>.pt` for the training pairs).

## Metric

`platonic.modalities.insectfrog.score(rows)`, primary metric `species_acc`: `platonic.modalities.bioacoustics.score`
and `parse` with this domain's `species.csv`. A caption's species is the one named first (leftmost, then longest
name; English or scientific name; aliases without qualifier when unambiguous; grey/gray, tree frog/treefrog and
apostrophes normalised). The scorer also returns `species_bacc`, `named`, the genus, family, order and class
accuracies, and `chance` = 1/85 = 1.18%. Every reference (4 templates x all val, test and training rows) and every
text row parses back to its own species. The validation pairs choose, the test pairs report. In the Platonic View
Search table the score is the search's reward: the R@1 over the distinct texts through one rotation fitted on half of
the validation pairs and scored on the other half, averaged over five random halvings, with mutual 10-NN breaking ties
(`python -m platonic.domain reward`).

## Anchor

`earthspecies/birdaves-biox-large`, the anchor of [`bioacoustics`](../bioacoustics/README.md), with the same network,
weight files, preprocessing and readout; its README gives the provenance and checksums. BirdAVES-biox-large (Earth
Species Project, github.com/earthspecies/aves, MIT) is a HuBERT-large pretrained by masked prediction of k-means
cluster ids on unlabeled audio only: the animal clips of FSD50K, AudioSet and VGGSound used by AVES-bio, plus
xeno-canto recordings. No text, no label and no species name enters its objective. The biox variant is used rather
than bioxn because bioxn was also pretrained on iNaturalist audio, the source of this domain.

It is embedded by `platonic/modalities/bioacoustics.py` (so `platonic/modalities/insectfrog.py` lists no model): the
raw 16 kHz waveform in [-1, 1] with no normalisation, each clip embedded unpadded, and the mean over time of the last
transformer layer's output as the feature (1024-d float32); `earthspecies/birdaves-biox-large:<i>` reads layer `i`
(1-24) instead.
