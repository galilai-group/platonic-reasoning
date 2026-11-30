# Domain `wearable`: 30-s wrist accelerometer window <-> activity description (Capture-24)

An input is 30 s of free-living wrist acceleration (x, y, z) recorded by an Axivity AX3. Its text is the activity
annotation of that time, written by annotators from the participant's wearable-camera images and mapped to the
Compendium of Physical Activities. No signal-text pair is used for training except the few-pair fits
(`../wearable-train/`). The text corpus (half A), the signal pool (half B), val and test come from pairwise disjoint
participants, and val and test pairs are used only for scoring. Raw data go to `runs/domains_raw/wearable/` (`RAW`
below).

## Files

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 78,919 | `text`, `pid`, `start`, `annotation`, `label` | captions of every good window of the 40 half-A participants (no signal kept); 140 distinct strings |
| `images.parquet` | 81,750 | `path`, `pid`, `start` | every good window of the 41 half-B participants (no caption attached) |
| `test.parquet` | 2,000 | `path`, `captions` (list[str], 1 per row), `pid`, `start`, `annotation`, `label` | 200 windows per activity class from the 50 test participants |
| `val.parquet` | 300 | same as test | 30 windows per activity class from the 20 val participants |
| `anchor.txt` | | | the anchor model id (one line) |
| `modality.txt` | | | `30-second wrist accelerometer recording` |
| `scripts/` | | | `build.py` (windows, splits, this folder and `../wearable-train/`) |
| `../wearable-train/val.parquet` | 81,750 | same as test | the pool windows with their own captions, same paths and order as `images.parquet`: training pairs for `fit:wearable-train:<k>` and the VLM fine-tunes only |

The build also writes a local `stats.json` (counts, class distribution of every split, participant ids, checks), which
is not tracked.

`pid` is the Capture-24 participant id. `start` is the window's first sample (local time, ISO). `annotation` is the raw
Capture-24 annotation string. `label` is its activity class from Capture-24's `annotation-label-dictionary.csv`
(`label:WillettsSpecific2018`).

**Window file.** `path` is an absolute `.npy` path, `RAW/npy/<pid>/<pid>_<YYYYMMDDTHHMMSS>.npy`. Each file is a float32
array **[3, 900]**: the x, y, z acceleration in **g** (gravity included, as calibrated by Capture-24, no normalisation),
**30 s at 30 Hz**, channels first. It is the anchor's input as the authors preprocess it: the 3,000 samples at 100 Hz
are linearly interpolated onto 900 points (`np.linspace(0, 1, n)` grids, as ssl-wearables' `resize`).

## Windows

Each participant's file (`P###.csv.gz`, about 24 h at 100 Hz) is cut into consecutive non-overlapping 30-s windows
from its first sample. A window is kept when it has no missing sample, exactly one non-empty annotation, and a duration
within 1% of 30 s. This is the authors' `is_good_quality` (ssl-wearables `data_parsing/make_capture24.py`) at 30 s
instead of 10 s. About 63% of windows qualify; the rest are unannotated (camera off, outside the annotated period) or
span an annotation change. 30 s is the window of the anchor's 30-s model and of the Capture-24 benchmarks (Walmsley
et al. 2020), and it gives a caption enough context, for instance to tell driving from sitting.

## Captions

The caption is the Capture-24 annotation, cleaned by `platonic.modalities.wearable.caption`: the parts are split on
";", and the MET value and the leading compendium code are dropped. "(generic)" is removed. The shorthand
"sitstand+activity", "sitstand+lowactivity" and "walking+activity" become "sit/stand with activity", "sit/stand with
low activity" and "walking with activity". The class words household-chores, manual-work and mixed-activity lose their
hyphen. The caption is led by its activity class in words, unless the description already starts with it. Examples:

- `7030 sleeping;MET 0.95` -> "sleeping"
- `occupation;office and administrative support;11580 office/computer work general;MET 1.5` -> "sitting; occupation;
  office and administrative support; office/computer work general"
- `leisure;sports;miscellaneous;17082 hiking or walking at a normal pace through fields and hillsides;MET 5.0` ->
  "mixed activity; leisure; sports; miscellaneous; hiking or walking at a normal pace through fields and hillsides"

The class prefix makes explicit the class a caption names. The dictionary's classes are not always implied by the
description: "walking on job and carrying light objects" is manual work under one hierarchy and walking under another,
and "buying foods or drinks as a takeaway" is mixed activity or standing. The class is a function of the annotation
string, so the prefix adds no information about the signal. The 206 dictionary annotations give 178 distinct captions,
and no caption carries two classes. Typos are kept as annotated ("office wok/computer work general").

Vocabulary: 140 distinct captions in `text.parquet`, 135 in the pool, 105 among the test captions. Captions average 7.5
words in text and 8.8 in test. 96.5% of test captions appear verbatim in `text.parquet`; this is a property of the
templated annotation, not pair leakage, since the participants are disjoint.

## Splits (by participant, seed 0; `scripts/build.py`)

The 151 participant ids of `metadata.csv` are sorted and permuted with `numpy.random.default_rng(0)`. The first 50
are **test**. **Val** is the fewest next participants (at least 10) whose windows hold at least 30 of every class:
20 participants. Of the remaining 81 participants, the first 40 are **text** (half A) and the last 41 the **pool**
(half B). Participant sets are pairwise disjoint (asserted). Half A's signals are deleted by the build, and half B's
captions appear only in `wearable-train`.

Test: for each of the 10 classes, 200 windows drawn without replacement (`default_rng(0)`, classes in the order of
`platonic.modalities.wearable.CLASSES`) from all good windows of the test participants with that class. Val: 30 per
class from the val participants. Rows are shuffled (seed 0). Test and val are therefore class-balanced; balanced
accuracy is invariant to the class proportions of the test set, and the balance only reduces the variance of rare
classes. Text, pool and training pairs keep the natural distribution (sleep 38%, sitting 35%, ...).

| class | test windows (participants) | all windows of test participants | pool windows | first 3,000 training pairs |
|---|---|---|---|---|
| sleep | 200 (48) | 38,714 | 31,351 | 1,185 |
| sitting | 200 (44) | 31,920 | 28,588 | 1,040 |
| standing | 200 (42) | 2,433 | 3,035 | 100 |
| walking | 200 (43) | 5,766 | 5,461 | 202 |
| vehicle | 200 (25) | 3,288 | 3,197 | 111 |
| bicycling | 200 (15) | 936 | 703 | 23 |
| sports | 200 (7) | 722 | 405 | 7 |
| household-chores | 200 (38) | 7,254 | 5,672 | 205 |
| manual-work | 200 (10) | 1,188 | 229 | 5 |
| mixed-activity | 200 (35) | 4,823 | 3,109 | 122 |

## Metric (`platonic.modalities.wearable.score(rows)`)

`rows = [{"pred": str, "refs": [str]}]`. `platonic.modalities.wearable.activity(text)` reads the class a text names,
after lower-casing and turning hyphens into spaces. Each class has word-boundary aliases
(`platonic.modalities.wearable.ALIASES`): sleep (sleep\*, asleep), sitting (sitting, seated), standing, walking
(walking, walk, walks), vehicle (vehicle, driving, car, bus, train), bicycling (bicycl\*, cycling, biking), sports
(sport, sports, gym, running, jogging, exercis\*), household chores (household chore(s), chore(s)), manual work (manual
work, manual labo(u)r), mixed activity. The class whose alias occurs first wins (ties: the longer match); the function
returns None if no alias occurs. On every caption of text and pool, the parsed class equals the dictionary class.

**Primary score: balanced accuracy**, the mean over the reference classes of the recall of the parsed class of `pred`
against that of `refs[0]`. Also returned: accuracy, macro-F1, `named` (the share of predictions that name a class) and
`exact` (exact-caption accuracy, ignoring case, hyphens and spacing). Chance is 0.1 for both accuracy and balanced
accuracy, because test is class-balanced, and a constant caption also scores 0.1 on both.

## Anchor

`OxWearables/ssl-wearables/harnet30`: the 30-s model of ssl-wearables (Yuan, Chan, Walmsley, Doherty et al.,
"Self-supervised learning for human activity recognition using 700,000 person-days of wearable data", npj Digital
Medicine 7:91, 2024; github `OxWearables/ssl-wearables` at commit `150550ea5d41800229c95e36f88f5bf0d2e7cf04`), its torch
hub entry `harnet30`: a 1-D ResNet-V2 (5 stages, 1,024 output channels) on [3, 900] = 30 s of x, y, z wrist
acceleration in g at 30 Hz. Checkpoint `model_check_point/mtl_30_best.mdl` in the repository (sha256
`885a4e3aa1cb3af2...`).

- **Training, no text and no label.** The checkpoint's tensors are the feature extractor and four linear heads
  (`aot_h`, `scale_h`, `permute_h`, `time_w_h`), the pretext tasks of its multi-task self-supervision (arrow of time,
  scaling, permutation, time warping), trained on unlabelled wrist accelerometry of the UK Biobank (Axivity AX3, about
  100k participants, 700k person-days per the paper). It holds no classifier tensor (the hub's head is created
  untrained and is not used), and no text, tokenizer or activity label is involved.
- **Reading.** The repository is cloned to `RAW/ssl-wearables` (commands below). `platonic/modalities/wearable.py`
  reads the network class from the clone by file path, loads the checkpoint with `weights_only`, strictly, into the
  feature extractor, and reads the feature extractor's global output, 1,024-d float32 (the authors'
  `forward_by_batches` readout); `platonic/domain.py` routes the models of `platonic.modalities.wearable.MODELS` there.
  Input as in the authors' preprocessing: raw g (gravity included, no normalisation), 100 Hz resampled to 30 Hz by
  linear interpolation. Only torch is needed, so no separate venv is used.
- **Second entry.** The 10-s model (`harnet10`, `mtl_best.mdl`, the paper's main model) is also in
  `platonic.modalities.wearable.MODELS`; it reads the mean of its features over the three 10-s thirds of a window.
- **Excluded.** Supervised activity classifiers (e.g. the Capture-24 benchmark models, ssl-wearables fine-tuned on
  Capture-24), IMU-text contrastive models (IMU2CLIP, IMU-language models) and any model fine-tuned on activity labels.

## Source, licence, access

Capture-24 (Chan, Walmsley, ... Doherty, "CAPTURE-24: A large dataset of wrist-worn activity tracker data collected in
the wild for human activity recognition", Scientific Data 11:1135, 2024). Oxford University Research Archive,
https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001 , file `capture24.zip`
(6,902,652,480 B, md5 82ce73c36f68e60124f17f235dc57ec2). It is an open download: no login, no registration, no terms
to accept. Licence: CC BY 4.0 (as stated by the dataset record and the paper). 151 participants (UK, aged 18-91;
`metadata.csv` gives an age band and sex), about 24 h each of AX3 wrist accelerometry at 100 Hz. The annotations come
from Autographer wearable-camera images (about every 20 s) and sleep diaries, using 206 distinct Compendium-based
labels. The archive contains `P001..P151.csv.gz` (columns time, x, y, z, annotation),
`annotation-label-dictionary.csv` and `metadata.csv`; it is unzipped to `RAW/capture24/data/capture24/`.

## Exact commands

Run from the repository root; each step starts after the previous one has finished.

```bash
RAW=$PWD/runs/domains_raw/wearable P=${PY:-python}; mkdir -p $RAW/capture24
sbatch $SLURM_CPU --cpus-per-task=4 --mem=8G --time=3:00:00 --wrap "cd $RAW/capture24 && \
  curl -sL --retry 5 -C - -o capture24.zip 'https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001/files/rpr76f381b' \
  && md5sum capture24.zip && mkdir -p data && cd data && unzip -q ../capture24.zip"
git clone https://github.com/OxWearables/ssl-wearables $RAW/ssl-wearables && git -C $RAW/ssl-wearables checkout 150550ea
sbatch $SLURM_CPU --cpus-per-task=16 --mem=96G --time=2:00:00 --wrap "$P -I data/domains/wearable/scripts/build.py windows \
  && $P -I data/domains/wearable/scripts/build.py build"
sbatch $SLURM_CPU --cpus-per-task=16 --mem=32G --time=2:00:00 --wrap "$P -m scripts.wearable_images 3000"
```

`scripts/wearable_images.py` draws windows as images for the VLM baselines only and writes the domains `wearable-img`
and `wearable-img-train`. Raw layout: `RAW/index/<pid>.parquet` (every good window of a participant: pid, start,
annotation, label, row, caption), `RAW/windows/<pid>.npy` ([n, 3, 900] of the 111 non-text participants), `RAW/npy/`
(one file per pool, val and test window), `RAW/png/` (the renderer's PNGs), `RAW/capture24/capture24.zip` (kept for
provenance; it can be deleted) and `RAW/ssl-wearables/` (anchor code and weights); about 17 GB in total.

The paper's pairs curve of this domain (the zero-pair map, the anchored maps and the rotations, captioned on val and
test) is produced by `sbatch $SLURM_GPU --gres=gpu:1 --cpus-per-task=16 --mem=200G --time=24:00:00 --requeue
scripts/slurm/domain_levels.sh wearable wearable jepa-wearable`; [docs/REPRODUCE.md](../../../docs/REPRODUCE.md) gives
the steps before it.

## Caveats

- The captions are templated Compendium descriptions, not free prose: 140 distinct strings, hierarchical, and
  sometimes inconsistent (see Captions). Annotations from camera images every ~20 s are noisy at 30-s resolution:
  Willetts et al. 2018 report imperfect inter-annotator agreement.
- Rare classes come from few participants: sports from 7 test participants, manual work from 10, bicycling from 15.
  The pool has only 405 sports and 229 manual-work windows, so the first 100 training pairs usually contain none, and
  the first 3,000 contain 7 and 5.
- Both the anchor's pretraining data (UK Biobank) and Capture-24 come from the Oxford group with the same device, which
  helps the anchor. Capture-24 was used by the paper only as a downstream fine-tuning benchmark, not for the released
  self-supervised weights (not independently verified).
- No time of day is given to any model, although in the data time of day strongly predicts sleep.
