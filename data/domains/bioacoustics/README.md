# Domain `bioacoustics`: an animal sound recording <-> the species that makes it

An input is a 16 kHz mono WAV clip (the first 20 s) of one iNatSounds recording; its caption names the species (English
and scientific name; two of the four templates add its class word and taxonomy). 150 species: 130 birds, 15 frogs and
toads, 2 insects (a cicada, a katydid), 3 mammals. No sound-caption pair is used for training except the
`bioacoustics-train` pairs that fit the map. The text corpus, the unlabeled pool, the training pairs, val and test come
from disjoint recordists (so disjoint recordings), and no val/test recording lies in a 0.01-degree cell (about 1 km)
holding a pool or training-pair recording.

## Files (`data/domains/bioacoustics/`)

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 27,601 | `text`, `species` | captions of recordings by the text recordists (audio never downloaded), text only; 57-300 per species |
| `images.parquet` | 5,973 | `path`, `id` | clips of the pool recordists, 40 per species before de-duplication, no caption |
| `val.parquet` | 298 | `path`, `captions` (4 str), `species`, `scientific`, `class`, `order`, `family`, `id`, `rights_holder` | 2 per species (2 species: 1) |
| `test.parquet` | 1,791 | same | 12 per species (9 species: 11) |
| `species.csv` | 150 | `common`, `scientific`, `class`, `order`, `family`, `genus` | the label space; read by `platonic/modalities/bioacoustics.py` |
| `anchor.txt` | | | the anchor model id (one line) |
| `modality.txt` | | | `animal sound recording` |
| `prompt.txt` | | | the instruction given to the audio-language baselines |
| `scripts/` | | | `build.py` (plan, fetch, write, check) |

`data/domains/bioacoustics-train/val.parquet`: 3,597 training pairs (24 per species, 3 species 23; recordings of the
train recordists), same columns as `test.parquet`, for `fit:bioacoustics-train:<k>` (k <= 3,597). The `check` step
also writes a local `stats.json` (counts, disjointness and site distances), which is not tracked.

`id` is the iNatSounds audio id (= the iNaturalist sound id). `species` = the English name (iNat/iNatSounds
`common_name`); `rights_holder` = the recordist. Paths are absolute:
`runs/domains_raw/bioacoustics/clips/<id % 100>/<id>.wav` (opaque names; the iNatSounds originals sit in
species-named folders, which must never be given to a model).

**Audio.** 16-bit PCM WAV, 16 kHz, mono: the first 20 s (or all, if shorter) of the iNatSounds original (22.05 kHz,
mono, 16-bit), resampled with `torchaudio.functional.resample`, no normalisation. Durations 3-20 s (recordings under
3 s are excluded). 16 kHz is the rate of AVES and of the audio front ends of Qwen3-Omni (Whisper-style 128-mel features)
and Gemma (USM audio encoder, at most 30 s per clip), so the same files serve the anchor and the audio-language
baselines. 16 kHz drops content above 8 kHz for every model alike (a few high-pitched songs, e.g. Golden-crowned
Kinglet, Brown Creeper, katydid harmonics, keep only their lower part); the 22.05 kHz originals are kept in
`runs/domains_raw/bioacoustics/inat/audio/` for encoders that want more.

## Captions (`scripts/build.py`, `caption`)

Four templates per species (k = 0..3), filled from iNatSounds' taxonomy, with "a"/"an" by spelling (a Eurasian):
0. `The sound of a Barred Owl (Strix varia).`
1. `A Barred Owl, Strix varia, calling: a bird of the family Strigidae.`
2. `Recording of Strix varia, the Barred Owl.`
3. `A bird calling: Barred Owl (Strix varia, order Strigiformes, family Strigidae).`

Class words: bird, frog (Anura), insect, mammal. val, test and train rows list all 4 as `captions`; each text row draws
one template (numpy `default_rng(0)`). iNatSounds has no call type (song, call, alarm), so captions do not name one.
The corpus is templated: 600 distinct strings (150 species x 4), 9.5 words on average, and every test caption occurs
verbatim in `text.parquet` by design (the caption is a function of the species), as in `physics`; captions are
therefore scored with the species metric, not BLEU.

## Metric (`platonic.modalities.bioacoustics.score(rows)`)

`rows` = `[{"pred": generated caption, "refs": captions}]`. `platonic.modalities.bioacoustics.parse(text)` returns the
species named first in the text (leftmost match; at one position the longest name), or None:
- text and names are normalised alike: ASCII lower case, apostrophes dropped, other punctuation -> space,
  "grey" -> "gray", "tree frog" -> "treefrog" (so "Grey Tree Frog", "Copes gray treefrog", "whip poor will" read);
- accepted names: the 150 English names, the 150 scientific names, and an English name without a leading qualifier
  (common, eurasian, european, northern, eastern, western, southern, american) when that rest is no other species'
  name or the end of one and not an ordinary word ("swift", "flicker" excluded): 27 such aliases, e.g. "raven",
  "starling", "chiffchaff", "screech owl"; not "nightingale" (Common / Thrush), "robin", "blackbird", "cuckoo",
  "goldfinch", "towhee". A name embedded in a longer variant also reads ("Eurasian Blackcap" -> Blackcap, "Common
  Chaffinch" -> Chaffinch). A species outside the 150 (e.g. "Northern Waterthrush") or a generic word ("a bird
  singing") reads as None, i.e. wrong.

Returned: `species_acc` (primary), `species_bacc` (mean per-species recall; equal to accuracy on the balanced test),
`named` (share of predictions naming one of the 150), `genus_acc`, `family_acc`, `order_acc` and `class_acc` (taxonomy
of the named species, from `species.csv`: partial credit for e.g. Gray Treefrog vs Cope's Gray Treefrog), and `chance`
(1/150 = 0.67%). The reference species is the parse of the first reference that names one; all 600 templates parse to
their own species.

## Splits and disjointness

- **Roles by recordist.** iNatSounds' own train/val/test share 3,943 / 3,337 / 3,798 recordists, so all 232,237
  recordings are pooled. Filters: species with an English name, recordings of at least 3 s (211,660 left). The 27,352
  recordists (`rights_holder`) are sorted and each draws a role with numpy `default_rng(0)`: text 0.30, pool 0.30,
  train 0.20, test 0.16, val 0.04. Recordists per role: pool 2,169, text 4,976, train 1,402, test 785, val 141; no
  recordist and no recording id is shared by two roles, and all 150 species are in each role.
- **Site filter.** A val/test candidate is dropped when its 0.01-degree lat/lon cell also holds a train or pool
  recording (9,202 of 47,487 candidates). A strictly site-disjoint split is impossible: linking recordists that share a
  cell makes one component holding 73% of the recordings at 0.01 degree (37% at 0.001 degree). After the filter, the
  median distance from a test recording to the nearest train/pool recording of any species is 10.5 km (537 of 1,791
  within 5 km, minimum 0.07 km across a cell edge), and to the nearest training pair of the same species 183 km (24
  within 5 km); val: 9.2 km and 149 km (7 within 5 km).
- **Species.** 333 species meet every quota after per-recordist caps; the 150 with the most recordings are kept.
  Quotas per species: test 12, val 2, train 24, pool 40, text at least 20 (at most 300 kept). Caps: at most 2 (test),
  1 (val), 3 (train), 5 (pool) recordings of one recordist per species, so no recordist dominates a species. Within a
  role and species, recordings are drawn in a seeded random order (pandas `sample(random_state=0)`).
- **De-duplication.** 41 clips whose original file bytes equal another planned recording's (one recording uploaded as
  several observations) are dropped: groups naming two species (multi-species recordings) entirely, same-species
  groups but one (pool 27, test 9, train 3, val 2). Afterwards no two clips share their bytes (md5 of the originals and
  of the 16 kHz samples). Recordings that contain a second species without being uploaded twice cannot be detected:
  iNat observations are single-label, so expect some label noise (background species).

## Anchor

`earthspecies/birdaves-biox-large`: BirdAVES-biox-large (Earth Species Project, 2024; github `earthspecies/aves`, code
MIT; now part of `earthspecies/avex`). A HuBERT-large: 7 convolutional layers (group norm) and 24 post-LN transformer
layers, d 1024, 16 heads, 315.4M parameters. Files: `birdaves-biox-large.torchaudio.pt` (1,261,870,749 B, sha256
`63050b72...2a92c5bf`) and `birdaves-biox-large.torchaudio.model_config.json` from
https://storage.googleapis.com/esp-public-files/birdaves/ (the authors' TorchAudio port), in
`runs/domains_raw/bioacoustics/aves/`.

- **Training, no text and no labels.** HuBERT pretraining (Hsu et al. 2021) is masked prediction of k-means cluster
  ids, whose targets come from MFCCs, then from the model's own features. AVES (Hagiwara, ICASSP 2023, arXiv
  2210.14493) trains it on unannotated audio only. The biox data are AVES-bio (FSD50K and the animal-sound subsets of
  AudioSet and VGGSound, 360 h) plus xeno-canto bird recordings, 2,570 h in all. Dataset labels only choose which clips
  enter the pool, never serve as targets. No caption, no species name, no tokenizer, no language-model weight. It is
  not BirdNET or Perch (supervised species classifiers), not BioLingual, NatureLM or CLAP (audio-text), and not any
  `esp-aves2` checkpoint (all fine-tuned with labels).
- **Why biox and not bioxn.** bioxn-large was also pretrained on iNaturalist audio, the source of this domain; biox
  never heard an iNatSounds recording, unless a recordist also uploaded it to xeno-canto (not checked).
- **Reading.** `platonic/modalities/bioacoustics.py` builds the network with `torchaudio.models.wav2vec2_model` (as the
  authors' `AVESTorchaudioWrapper` does) and loads the weights with `weights_only`, strictly; `platonic/domain.py`
  routes the model there. Input: the clip's waveform at 16 kHz mono in [-1, 1], no normalisation. Readout: the mean
  over time of the last transformer layer (the authors' `extract_features(layers=-1)`), 1024-d float32;
  `earthspecies/birdaves-biox-large:<i>` reads layer i (1-24) instead. Clips are embedded unpadded (batches hold
  equal-length clips only), as the authors advise, because HuBERT is not padding-invariant.

## Why out of distribution for audio-language models

The audio-text corpora these models learn from describe animals generically. The AudioSet ontology stops at Bird /
Bird vocalization / Chirp, tweet / Squawk / Pigeon, dove / Crow / Owl / Duck / Goose / Frog / Cricket / Insect, and
AudioSet-derived captions (AudioCaps, AudioSetCaps, WavCaps' AudioSet part) essentially never name one of these
species. WavCaps' ChatGPT rewriting removed most of the species names that its BBC and FreeSound sources had (e.g.
"Greengrocer Cicada (Cyclochila virens) - close-up stridulation" -> "A bug is stridulating."), and Auto-ACD's species
mentions come almost all from VGGSound's few species classes. An audio-language model may know a handful of iconic
species, but hardly the 150, and certainly not pairs such as Gray vs Cope's Gray Treefrog, Common vs Thrush
Nightingale, Winter vs Pacific Wren or the reed warblers. This concerns only the text side of public data; the
training sets of Qwen3-Omni and Gemma are not public.

## Sources, licences, sizes

- **iNatSounds** (Chasmai, Shepard, Maji, Van Horn, "The iNaturalist Sounds Dataset", NeurIPS 2024 Datasets &
  Benchmarks; github `gvanhorn38/iNatSounds`; arXiv 2506.00343): 232,237 research-grade iNaturalist sound
  observations, 5,569 species, 27,352 recordists. Annotations `{train,val,test}.json.tar.gz` (22 MB) and audio
  `{train,val,test}.tar.gz` (86.2 + 26.7 + 28.0 GB) from `https://ml-inat-competition-datasets.s3.amazonaws.com/sounds/2024/`
  (public bucket, no login). Per-recording licences are CC0, CC-BY or CC-BY-NC(-SA/-ND) (the `license` field).
- The archives are streamed (curl | tar) and only the 11,700 planned recordings are written (9.8 GB of 22.05 kHz
  originals; 4.9 GB of 16 kHz clips); the archives themselves are not stored. Raw files under
  `runs/domains_raw/bioacoustics/`: `inat/ann/` (annotations), `inat/inat_meta.parquet` (all recordings),
  `manifest.parquet` (the private provenance record: role, species, recordist and coordinates of every used recording,
  including the text rows; never give it to training code), `members-*.txt` (tar members), `inat/audio/` (originals),
  `clips/` (the 16 kHz clips) and `aves/` (the anchor weights).

## Exact commands

Run from the repository root; each step starts after the previous one has finished.

```bash
S=data/domains/bioacoustics/scripts; A=runs/domains_raw/bioacoustics/aves
python -I $S/build.py plan                    # CPU, metadata only (seconds)
sbatch $SLURM_CPU --cpus-per-task=6 --mem=16G --time=6:00:00 --wrap "python -u -I $S/build.py fetch"
sbatch $SLURM_CPU --cpus-per-task=32 --mem=64G --time=2:00:00 --wrap "python -u -I $S/build.py write"
sbatch $SLURM_CPU --cpus-per-task=32 --mem=64G --time=2:00:00 --wrap "python -u -I $S/build.py check"
mkdir -p $A && (cd $A && curl --remote-name-all https://storage.googleapis.com/esp-public-files/birdaves/birdaves-biox-large.torchaudio.{pt,model_config.json})
```

The paper's pairs curve of this domain (the zero-pair map, the anchored maps and the rotations, captioned on val and
test) is produced by `sbatch $SLURM_GPU --gres=gpu:1 --cpus-per-task=16 --mem=200G --time=24:00:00 --requeue
scripts/slurm/domain_levels.sh bioacoustics bioacoustics jepa-bioacoustics`;
[docs/REPRODUCE.md](../../../docs/REPRODUCE.md) gives the steps before it.
