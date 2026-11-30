# Domain `eeg`: 30-s sleep-EEG epoch <-> sleep technologist's scoring (PhysioNet/CinC Challenge 2018, MGH)

An input is one 30-s epoch of a clinical overnight polysomnogram (PSG); its caption is the scoring of that epoch by the
Massachusetts General Hospital sleep laboratory's certified technologists: the AASM sleep stage, then each scored event
overlapping the epoch ("Stage N2 sleep. Respiratory effort-related arousal. Hypopnea."). No epoch-caption pair is used
for training except the few-pair fits (`../eeg-train/`): the text corpus and the signal pool come from disjoint
subjects, and val/test pairs are only for scoring. Raw data go to `runs/domains_raw/eeg/c2018/` (`RAW` below).

Free-text clinical EEG reports (TUH EEG), SHHS/MESA (NSRR) and the Harvard EEG Database (BDSP) all require a signed
data-use agreement, so the captions are statement-style, templated from the technologists' annotations.

## Files

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 418,666 | `text`, `record`, `epoch`, `stage` | captions of every scored epoch of the 464 half-A subjects (text only: their signals are never downloaded) |
| `images.parquet` | 11,964 | `path`, `record`, `epoch` | epochs of the 300 half-B subjects, 40 random scored epochs each (36 dropped, below); no caption attached |
| `test.parquet` | 1,991 | `path`, `captions`, `record`, `epoch`, `stage` | 10 random scored epochs of each of 200 test subjects (9 dropped) |
| `val.parquet` | 298 | same as test | 10 random scored epochs of each of 30 val subjects (2 dropped) |
| `../eeg-train/val.parquet` | 11,964 | same as test | the pool epochs with their captions: the training pairs of `fit:eeg-train:<k>` |
| `modality.txt` | | | `30-second sleep EEG recording` |
| `anchor.txt` | | | the anchor model id (one line) |
| `scripts/` | | | `c2018.py` (select, download, build), `venv.sh` (creates the isolated venv `runs/eeg_venv`) |

`captions` is a list of one string; `stage` is the reference stage (W, N1, N2, N3, R), for convenience only. The build
also writes a local `stats.json` (counts and checks), which is not tracked.

**Segment file.** `path` is an absolute `.npy`, `RAW/npy/<record>/<record>_e<epoch:04d>.npy`: float16 **[8, 6000]**
= 30 s at **200 Hz** (the recordings' native rate, also that of CBraMod, REVE and LaBraM), in **uV**, rows **F3-M2,
F4-M1, C3-M2, C4-M1, O1-M2, O2-M1** (EEG, each referred to the contralateral mastoid), **E1-M2** (EOG), **Chin1-Chin2**
(chin EMG). Epoch k spans samples [6000 k, 6000 k + 6000) of the record, which are the scoring epochs (every stage mark
falls on such a boundary). Values are the WFDB digital samples (gain 1 adu/uV, baseline 0, read with wfdb 4.3.1),
unfiltered; float16 keeps 1-uV resolution below 2,048 uV. The anchor reads only the 6 EEG rows, and so do the VLM
images. The PSG's respiratory, SaO2 and ECG channels are not kept.

Dropped: epochs with a non-finite sample (none) or an EEG channel constant over the whole epoch (a disconnected
lead): 9 test, 2 val, 36 pool.

## Source and licence

PhysioNet/Computing in Cardiology Challenge 2018, "You Snooze, You Win" (Ghassemi et al., CinC 2018;
https://physionet.org/content/challenge-2018/1.0.0/), Open Access on PhysioNet (no login, no agreement; the bucket
has no LICENSE file, so the licence is that of the project page). 1,983 PSGs of 1,985 subjects of the MGH sleep
laboratory, recorded for the diagnosis of sleep disorders; 13 channels at 200 Hz. Only the 994 `training` records carry
annotations; there is one record per subject (the challenge's description), so a record is a subject here. Age 18-90
(mean 55), 66% male (`age-sex.csv`; balanced across splits). Files are fetched from PhysioNet's AWS Open Data mirror
(`https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/`), which is much faster than physionet.org, and every
`.mat` is checked against the official `SHA256SUMS.txt`.

Downloaded: `RECORDS`, `SHA256SUMS.txt`, `age-sex.csv`, the paper, `new-arousals.zip` (unused), the `.arousal` (WFDB
annotations) and `.hea` files of all 994 training records (12 MB), and the `.mat` signals of the 530 test, val and B
records only (71 GB). The 464 half-A records contribute text only. Total under `runs/domains_raw/eeg/`: about 73 GB.

## Captions (`scripts/c2018.py`)

From each record's `.arousal` annotations: stage marks (W, N1, N2, N3, R) hold until the next mark; epochs before the
first mark are unscored and never used. Events are `(label ... label)` intervals. A caption is the stage sentence
("Wake." / "Stage N1 sleep." / "Stage N2 sleep." / "Stage N3 sleep." / "REM sleep."), then one sentence per event type
overlapping the epoch by at least min(3 s, the event's duration), in this fixed order: Spontaneous arousal.,
Respiratory effort-related arousal., Arousal with limb movement., Arousal with bruxism., Arousal with snoring., Arousal
with noise., Obstructive apnea., Central apnea., Mixed apnea., Hypopnea., Partial airway obstruction.,
Hypoventilation., Cheyne-Stokes breathing.

The vocabulary is small: 104 distinct captions in the corpus, 41 in test, 3 words on average; every test caption occurs
in the corpus (a property of templated scoring, not pair leakage). Statement counts in test: Stage N2 814, Wake 410,
Stage N1 287, REM 254, Stage N3 226, Hypopnea 195, RERA 107, Obstructive apnea 101, Central apnea 72, Mixed apnea 12;
23% of test epochs carry at least one event. Stage shares (test): N2 41%, W 21%, N1 14%, R 13%, N3 11%.

Apneas and hypopneas are scored from airflow, effort and SaO2, which no input here shows; arousals are EEG events. They
are kept because they are part of the scoring, and both the anchor and the VLMs see the same 6 EEG channels.

## Splits (by subject, seed 0; `scripts/c2018.py select`)

The 994 annotated records are sorted and permuted with `numpy.random.default_rng(0)`: the first 200 are test, the next
30 val, the next 300 B (pool and training pairs), the remaining 464 A (text). Then, with the same generator and records
in sorted order: 10 random scored epochs per test or val record, 40 per B record, none for A (A's text is all its
scored epochs). The subject sets of A, B, test and val are pairwise disjoint (checked by the build).

## Metric (`platonic.modalities.eeg.score(rows)`)

rows = `[{"pred": str, "refs": [str]}]`. Primary: **balanced accuracy of the sleep stage** named by the caption
(`platonic.modalities.eeg.stage`: the earliest stage phrase in the lower-cased text, e.g. "REM", "stage 2", "N3",
"slow-wave sleep", "awake"; "non-REM" is not REM), the mean recall over the 5 reference stages; chance and any constant
caption score 0.2. Also returned: stage accuracy, the share of predictions naming a stage, and the statement micro- and
macro-F1 (statements are the sentences split on `.` and `;`, lower-cased; the macro average is over statements with at
least 20 references, 9 in test).

## Anchor

`braindecode/cbramod-pretrained`: CBraMod (Wang et al., "CBraMod: A Criss-Cross Brain Foundation Model for EEG
Decoding", ICLR 2025, arXiv 2412.07236), the pretrained checkpoint as hosted by braindecode (HF
`braindecode/cbramod-pretrained` at revision `20102c9bf86fe1112e9d0542b33315bd0c5bbc94`, BSD-3). Its 211 tensors are
exactly those of the authors' release (HF `weighting666/CBraMod`, `pretrained_weights.pth` at
`500543c7e30bda1b22bfd51a49301b238dee21fd`). It is a 12-layer criss-cross transformer (spatial and temporal attention
in parallel halves), d_model 200, 4.9M parameters, with 1-s patches (200 samples) and a convolutional positional
encoding (no channel identity, so any montage).

- **Training, no text.** Masked EEG patch reconstruction (50% of patches masked, MSE on the raw patch) on the Temple
  University Hospital EEG corpus (TUEG; 19 channels, 200 Hz, over 9,000 h after cleaning). The loss reads only EEG
  samples: no label, no clinician report, no tokenizer, no language-model weight. TUEG is routine clinical EEG; the
  model never saw these MGH sleep recordings.
- **Reading.** `platonic/modalities/eeg.py` loads it with braindecode 2.0.0's CBraMod class in the isolated venv
  `runs/eeg_venv` (`scripts/venv.sh`); `platonic/domain.py` routes every model of `platonic.modalities.eeg.MODELS` there
  and caches the features under `runs/domains/eeg/`. Input: the 6 EEG rows, zero-phase FIR band-pass 0.3-35 Hz (mne
  `firwin`), divided by 100 uV, which is the authors' sleep-staging (ISRUC) preprocessing; 6 channels x 30 patches.
  Readout: the mean of the 6 x 30 output tokens of the encoder, before the reconstruction head `proj_out` (the
  authors' fine-tuning code replaces it by the identity): 200-d, float32.
- **Other EEG-only encoders.** `ANCHOR=<name>` reads `brain-bzh/reve-base` (REVE, masked autoencoder on 60k h of EEG;
  attention-pooling readout, or its mean token with `brain-bzh/reve-base/mean`) or `braindecode/labram-pretrained`
  (LaBraM-base, masked prediction of neural-tokenizer codes) instead; CBraMod was chosen among them on the validation
  split. Supervised sleep stagers, SleepFM (multimodal contrastive) and EEG-language models were excluded because they
  are trained with labels or text. braindecode's CBraMod class was not compared with the authors' GitHub code (its
  weights are identical); its REVE port matches the authors' code.

## VLM images

`scripts/eeg_images.py` draws an epoch as a 30-s page of its 6 EEG channels (0.3-35 Hz display filter, one fixed
sensitivity: traces 210 uV apart, clipped at +-150 uV, 1-s grid, 75 uV scale bar), 1000 x 560 px, into
`runs/domains_raw/eeg/png/<record>_e<epoch>.png`: all val and test epochs and the first 3,000 training pairs after the
seed-0 shuffle. It also writes the domains `eeg-img` (val/test with PNG paths) and `eeg-img-train`, which only the VLM
baselines read.

## Exact commands

Run from the repository root; each `sbatch` step starts after the previous one has finished.

```bash
RAW=$PWD/runs/domains_raw/eeg/c2018; PY="$PWD/runs/eeg_venv/bin/python -I $PWD/data/domains/eeg/scripts/c2018.py"
bash data/domains/eeg/scripts/venv.sh                                                  # CPU, about a minute
B=https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0; mkdir -p $RAW/meta $RAW/training
for f in RECORDS SHA256SUMS.txt age-sex.csv challenge2018cinc.pdf new-arousals.zip; do curl -s -o $RAW/meta/$f $B/$f; done
grep training $RAW/meta/RECORDS | cut -d/ -f2 | xargs -P 16 -I{} sh -c "mkdir -p $RAW/training/{} && for e in arousal hea; do curl -s -o $RAW/training/{}/{}.\$e $B/training/{}/{}.\$e; done"
sbatch $SLURM_CPU --cpus-per-task=16 --mem=32G --time=0:30:00 --wrap "$PY select $RAW"
sbatch $SLURM_CPU --cpus-per-task=16 --mem=16G --time=4:00:00 --wrap "$PY download $RAW 16"
sbatch $SLURM_CPU --cpus-per-task=16 --mem=96G --time=2:00:00 --wrap "$PY build $RAW $PWD/data/domains"
sbatch $SLURM_CPU --cpus-per-task=32 --mem=64G --time=2:00:00 --wrap "python -m scripts.eeg_images 3000"
```

The paper's pairs curve of this domain (the zero-pair map, the anchored maps and the rotations, captioned on val and
test) is produced by `sbatch $SLURM_GPU --gres=gpu:1 --cpus-per-task=16 --mem=200G --time=24:00:00 --requeue
scripts/slurm/domain_levels.sh eeg eeg jepa-eeg`; [docs/REPRODUCE.md](../../../docs/REPRODUCE.md) gives the steps
before it.

## Caveats

- Captions are short templated statements (stage and events), not free text; the stage carries most of the content.
- Respiratory events are not visible in EEG; they are predictable only through correlates (arousals, stage).
- Pretraining overlap: CBraMod saw only TUH EEG, never these MGH PSGs. REVE's 92 pretraining datasets (arXiv
  2510.21585, appendix) list no sleep PSG corpus and not this challenge as far as its text shows (part of its OpenNeuro
  list is given by id only). LaBraM was pretrained on about 20 BCI and clinical sets (TUH, SEED, ...). None saw text.
- Test has 10 epochs per subject and 200 subjects, so test rows are not independent within a subject.
