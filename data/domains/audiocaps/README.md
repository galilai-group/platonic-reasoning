# Domain `audiocaps`: sound <-> text (AudioCaps)

AudioCaps in the standard domain layout, where the "images" are audio clips. No clip-caption pair is used for
training: the text corpus and the audio pool come from disjoint halves of the AudioCaps training clips, and the
validation and test pairs are only used for choosing and scoring.

## Files (`data/domains/audiocaps/`)

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 22,589 | `text` | captions of train half A only (one caption per training clip), used as text only |
| `images.parquet` | 22,589 | `path` | audio of train half B only (no captions) |
| `test.parquet` | 883 | `path`, `captions` (list[str]), `id` | the official test split: 882 clips x 5 captions + 1 clip x 1 caption = 4,411 references |
| `val.parquet` | 300 | `path`, `captions`, `id` | 300 of the 445 official validation clips (seed 0): 299 x 5 captions, 1 x 3 |
| `modality.txt` | | | `sound recording` (the words that fill the generic view prompts) |

The build also writes `stats.json` with its counts. `id` is `<youtube_id>_<start_s>`. Every `path` is an absolute path
to a WAV file under `$PLATONIC_ROOT/runs/domains_raw/audio/audiocaps/audio/{train,validation,test}/<id>.wav`.

The audio is kept as published: WAV PCM s16le at 24 kHz, with 2 channels for 42,923 clips, 1 for 3,443 and 6 for 140,
so readers downmix to mono. Most clips last 10.0 s (mean 9.86 s, minimum 0.59 s). The anchor reads them resampled to
16 kHz.

The training pairs that the pairs curves fit maps on (never a validation or test row) form the separate domain
[`audiocaps-train`](../audiocaps-train/README.md), built by `python -m scripts.train_pairs audiocaps`.

## Splits and disjointness

- Official splits of the mirror: train 45,178 clips (one caption each), validation 445 clips (2,223 captions), test 883
  clips (4,411 captions). No YouTube id appears in two splits. The mirror has fewer clips than the official AudioCaps
  v1 release because of YouTube takedowns (883 test clips instead of 975). One test clip (`PWjEfOkb6ro_21`) has one
  caption instead of five; filtering on `captions.map(len) == 5` leaves 882.
- Train halves A and B: the training clip ids are sorted, permuted with `numpy.random.default_rng(0)` and split
  22,589 / 22,589. The captions of A go to `text.parquet` and the audio of B goes to `images.parquet`, so the pool and
  the corpus come from disjoint clips. The audio of A and the captions of B stay on disk unused (audio in
  `audio/train/`, all captions in `runs/domains_raw/audio/audiocaps/all_captions.parquet`).
- `val`: `default_rng(0).choice(445, 300)` over the sorted validation ids.
- Exact-string duplicates are kept, since AudioCaps reuses generic captions and they are not pair leakage: 670 text
  rows (167 distinct strings such as "A man speaking") equal some test caption, and 1,882 clips of half B have a
  caption string that also occurs in half A.
- AudioCaps clips are AudioSet clips, so an anchor pretrained on AudioSet has heard the test audio, though never its
  captions.

## Sources and licences

- Audio and captions: the Hugging Face dataset `OpenSound/AudioCaps` (parquet with inline WAV bytes, 473 shards,
  43.9 GB), public and not gated; its card states `cc-by-nc-4.0`. The AudioCaps captions (Kim et al., NAACL 2019,
  github.com/cdjkim/audiocaps) are MIT. The audio is YouTube content from AudioSet, owned by its uploaders: research
  use only, do not redistribute. YouTube itself is not scraped.
- Larger sound-description corpora (WavCaps, AudioSetCaps, Auto-ACD) are not used. They caption AudioSet clips too:
  AudioSetCaps covers every AudioCaps test and validation clip, Auto-ACD 118 test clips, and the AudioSet part of
  WavCaps 167 test clips (all listed in its `blacklist_exclude_test_ac.json`). Any use of them must first drop the test
  and validation YouTube ids.

## Download and build

From the repository root:

```bash
# download (about 44 GB)
sbatch $SLURM_CPU --cpus-per-task=16 --mem=64G --time=6:00:00 \
  --wrap "bash data/domains/audiocaps/scripts/download.sh"
#   -> snapshot_download('OpenSound/AudioCaps', repo_type='dataset', local_dir=runs/domains_raw/audio/audiocaps/hf)
# extract the WAV files and build the parquets (CPU)
python -I data/domains/audiocaps/scripts/build.py audiocaps
```

Raw files: `runs/domains_raw/audio/audiocaps/{hf/, audio/, all_captions.parquet, clips.parquet}`. If `clips.parquet`
already exists, the build resumes from the extracted audio instead of decoding the shards again.

## Metric

Captions are scored by CIDEr (prh-proof's `metrics.caption_scores`, pycocoevalcap with the PTB tokenizer) against all
references of each test clip; the validation pairs choose, the test pairs report. In the Platonic View Search table the
domain is scored by the search's reward: the R@1 over the distinct texts through one rotation fitted on half of the
validation pairs and scored on the other half, averaged over five random halvings, with mutual 10-NN breaking ties
(`python -m platonic.domain reward`).

## Anchor

`worstchan/EAT-large_epoch20_pretrain`: EAT-large (Efficient Audio Transformer), pretrained by self-supervised
utterance-frame bootstrapping on AudioSet-2M audio only, with no text and no labels; MIT licence. It is the plain
pretrained checkpoint, not the `*_finetune_AS2M` variants, which are fine-tuned on AudioSet labels. Its Hugging Face
repository ships remote code, which was reviewed before use; `platonic/domain.py` builds the network from that code and
loads `model.safetensors`.

Preprocessing, as on the model card: mono waveform resampled to 16 kHz, mean removed, Kaldi fbank (128 mel bins, Hann
window, 10 ms shift, no dither), padded or cut to 1,024 frames (10.24 s), normalised by (x + 4.268) / (2 x 4.569).
Readout: the [CLS] token of the encoder, the target of its utterance-level objective. Audio-text models (CLAP and its
variants, Pengi, Whisper, audio-language model encoders) and every label-supervised audio model are excluded as anchors.
