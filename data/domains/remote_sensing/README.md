# Domain `remote_sensing`: aerial and satellite scene captioning

Four standard remote-sensing captioning benchmarks (RSICD, UCM-Captions, Sydney-Captions, NWPU-Captions), 5 captions
per image, with the official Karpathy-style splits of each dataset's `dataset_*.json`. The text corpus (half A) and the
image pool (half B) come from disjoint training images; val and test are official val and test images and are only
for scoring. Raw data go to `runs/domains_raw/remote_sensing/` (`$R` below).

## Files

| file | rows | content |
|---|---|---|
| `text.parquet` | 76,956 | `text`, `dataset`: captions of the half-A training images, used as text only (no image ids kept) |
| `images.parquet` | 18,052 | `path`, `dataset`: half-B training images, absolute paths, no captions |
| `test.parquet` | 4,511 | `path`, `captions` (list of 5 str), `dataset`: the full official test split of each dataset |
| `val.parquet` | 433 | same columns: min(125, n) official val images per dataset, seed 0 |
| `anchor.txt` | | the anchor model id (one line) |
| `modality.txt` | | `satellite or aerial image` |
| `extra_skyscript_text.parquet` | 2,589,401 | optional, not part of the standard layout: image-free OSM-derived aerial text (`text`, `source`) |
| `scripts/` | | `download.sh`, `prepare_rs.py`, `build_rs.py`, `skyscript_rs.py` (below) |

`../remote_sensing-train/val.parquet` holds 19,643 training pairs (the training images of both halves with their five
captions; NWPU capped at RSICD's count, seed 0, so that a map fitted on it is not an NWPU map). It is written by
`python -m scripts.train_pairs remote_sensing` and only fits maps (`fit:remote_sensing-train:<k>`, the first k after a
seed-0 shuffle); it never holds a test or validation image.

Per dataset (images; `text_rows` = captions after dropping exact repeats within one image):

| dataset | total | train | half A (text) | text_rows | half B (= images.parquet) | official val | val.parquet | test.parquet | excluded |
|---|---|---|---|---|---|---|---|---|---|
| rsicd | 10,921 | 8,734 | 4,367 | 8,856 | 4,366 | 1,094 | 125 | 1,093 | 1 train dup + 969 val unused |
| ucm | 2,100 | 1,680 | 840 | 4,009 | 840 | 210 | 125 | 210 | 85 val unused |
| sydney | 613 | 497 | 249 | 1,159 | 248 | 58 | 58 | 58 | 0 |
| nwpu | 31,500 | 25,200 | 12,599 | 62,932 | 12,598 | 3,150 | 125 | 3,150 | 3 train dups + 1 val dup + 3,024 val unused |
| all | 45,134 | 36,111 | 18,055 | 76,956 | 18,052 | 4,512 | 433 | 4,511 | |

Image files stay on disk in their original format and resolution: RSICD JPEG 224x224, UCM TIFF 256x256, Sydney TIFF
500x500, NWPU JPEG 256x256, all RGB. The prepare step decodes all 45,134 source images with PIL, and the build step
decodes every path of `images`, `test` and `val.parquet` again.

## Sources, access, licences

| dataset | captions + split | images | licence (as found) |
|---|---|---|---|
| RSICD (Lu et al., TGRS 2017) | `dataset_rsicd.json` from https://github.com/201528014227051/RSICD_optimal | `RSICD_images.zip`, the Git LFS object of the same repository (sha256 `0d3ebda1...4b91d10`, matches the LFS pointer) | No licence file; "please cite". Imagery from Google Earth, Baidu Map, MapABC, Tianditu. Research use. |
| NWPU-Captions (Cheng et al., TGRS 2022) | `dataset_nwpu.json` from https://github.com/HaiyanHuang98/NWPU-Captions | `NWPU_images.tar.gz`, the Git LFS object of the same repository (sha256 `720d6c34...ddbec`, matches the pointer); 31,499 of 31,500 jpgs, `airplane_111.jpg` taken from the NWPU-RESISC45 copy in HF `KhangTruong/NWPU-Caption` (`02_NWPU_RESISC45.tar`) | No licence file. Images are NWPU-RESISC45 (Google Earth), research use. |
| UCM-Captions (Qu et al., CITS 2016) | original `dataset.json` from HF `KhangTruong/UCM` | 2,099 original TIFFs (bytes stored in that repository's parquet under their original names `k.tif`); `2100.tif` missing there, filled from UC Merced Land Use (HF `torchgeo/ucmerced`, `UCMerced_LandUse.zip`) | No licence stated by the authors or the mirror. Imagery: UC Merced Land Use (USGS National Map, public domain; torchgeo tags it cc0-1.0). |
| Sydney-Captions (Qu et al., CITS 2016) | original zip (`dataset.json` + `images/*.tif`) from HF `isaaccorley/Sydney-Captions` | same zip | No licence from the authors. The mirror is tagged apache-2.0 by its uploader, which is not authoritative. Imagery: Google Earth (Sydney). |

The official RSICD README links Google Drive, Baidu and MEGA for the images and Baidu and MEGA for UCM and Sydney; the
Git LFS and Hugging Face mirrors above are used instead, and their checksums or pixels were verified. Source sha256:
`dataset_rsicd.json` 5e342037...; `dataset_nwpu.json` 70f91305...; UCM `dataset.json` d21094cc...; KhangTruong/UCM
parquet 82a4733d...; `UCMerced_LandUse.zip` 06c539ef...; `02_NWPU_RESISC45.tar` 5e15da72...; `Sydney_captions.zip`
56c719de... The dataset licences are unstated by the authors (research use assumed); check them before any
redistribution.

## Exact commands

Run from the repository root; each step starts after the previous one has finished.

```bash
R=$PWD/runs/domains_raw/remote_sensing; S=data/domains/remote_sensing/scripts
bash $S/download.sh                                   # about 3.9 GB, no GPU
sbatch $SLURM_CPU --cpus-per-task=16 --mem=64G --time=4:00:00 --wrap "python -I $S/prepare_rs.py $R"
sbatch $SLURM_CPU --cpus-per-task=16 --mem=64G --time=4:00:00 --wrap "python -I $S/build_rs.py $R data/domains/remote_sensing 10 7"
sbatch $SLURM_CPU --cpus-per-task=16 --mem=64G --time=4:00:00 --wrap "python -I $S/skyscript_rs.py $R data/domains/remote_sensing"
python -m scripts.train_pairs remote_sensing          # ../remote_sensing-train
```

- `download.sh` fetches the files listed above (and the two SkyScript CSVs) into `$R`.
- `prepare_rs.py $R` extracts the archives, writes the UCM TIFFs, decodes every image and computes the duplicate
  features. It writes `$R/manifest_records.parquet`, `$R/manifest_feats.parquet`, `$R/dup_candidates.parquet` and
  `$R/thumbs32.npy`.
- `build_rs.py $R <this folder> 10 7` (maximum dHash Hamming distance 10, maximum thumbnail mean absolute difference 7)
  makes the splits, writes the parquets and decodes every path. It also writes `$R/split_manifest.parquet` (dataset,
  filename, split, `role` = A/B/val/test/excluded:*, duplicate `group`); that file is the private provenance record and must
  not be given to training code.
- `skyscript_rs.py $R <this folder>` writes `extra_skyscript_text.parquet`.

The paper's pairs curve of this domain (the zero-pair map, the anchored maps and the rotations, captioned on val and
test by the decoder `dec-rs`) is produced by `DEC=dec-rs sbatch $SLURM_GPU --gres=gpu:1 --cpus-per-task=16 --mem=200G
--time=24:00:00 --requeue scripts/slurm/domain_levels.sh remote_sensing aerial jepa-remote_sensing`;
[docs/REPRODUCE.md](../../../docs/REPRODUCE.md) gives the steps before it.

## Split code (exact; from `build_rs.py`)

```python
SEED, VAL_PER_DS, ORDER = 0, 125, ['rsicd', 'ucm', 'sydney', 'nwpu']
# df: one row per image (dataset, filename, split from dataset_*.json, captions, path, group = duplicate-group id)
test_g = set(df.group[df.split == 'test'])
df['role'] = ''
df.loc[df.split == 'test', 'role'] = 'test'
for ds in ORDER:   # val: official val images not duplicating a test image, min(125, n), seed 0
    c = df[(df.dataset == ds) & (df.split == 'val') & ~df.group.isin(test_g)].sort_values('filename')
    df.loc[c.sample(n=min(VAL_PER_DS, len(c)), random_state=SEED).index, 'role'] = 'val'
val_g = set(df.group[df.role == 'val'])
df.loc[(df.split == 'val') & (df.role == ''), 'role'] = 'excluded:val_not_sampled'
df.loc[(df.split == 'val') & (df.role == 'excluded:val_not_sampled') & df.group.isin(test_g), 'role'] = 'excluded:val_dup_of_test'
tr = df.split == 'train'
df.loc[tr & df.group.isin(test_g), 'role'] = 'excluded:train_dup_of_test'
df.loc[tr & (df.role == '') & df.group.isin(val_g), 'role'] = 'excluded:train_dup_of_val'
for ds in ORDER:   # halves A/B: permute duplicate groups (= single images unless duplicated) with seed 0, fill A to half
    m = tr & (df.role == '') & (df.dataset == ds)
    half = m.sum() / 2
    prior = df[df.role.isin(['A', 'B'])].groupby('group').role.first()  # cross-dataset dup groups keep the half
    inh = m & df.group.isin(prior.index)                                # chosen by an earlier dataset
    df.loc[inh, 'role'] = df.group[inh].map(prior)
    m = m & ~inh
    first = df[m].groupby('group').filename.min().sort_values()  # units in a stable order (min filename)
    g = df[m].groupby('group').size().loc[first.index]
    perm = np.random.default_rng(SEED).permutation(len(g))
    n, A = int((df.role[inh] == 'A').sum()), set()
    for k in g.index[perm]:
        if n >= half: break
        A.add(k); n += g[k]
    df.loc[m & df.group.isin(A), 'role'] = 'A'
    df.loc[m & (df.role == ''), 'role'] = 'B'
# text.parquet  = captions of role A (' '.join(s.split()) whitespace-normalised, exact repeats within an image dropped)
# images.parquet = paths of role B;  test/val.parquet = role test/val with all 5 reference captions (whitespace-normalised)
```

With no duplicates this is a plain seed-0 permutation of each dataset's training images into halves. The build checks
that no path is shared by `images` and `test`/`val`, or by `val` and `test`; that no duplicate group mixes A and B; and
that no group touching test or val has an A or B member.

## Exclusions and fixes

- **Official val images not sampled into `val.parquet` (4,078)** are excluded from every file, which keeps the text
  and image pools to training images only and the validation set small.
- **Duplicates.** Each image gets an exact pixel md5, a 64-bit dHash and a 32x32 grayscale thumbnail. Two images are
  duplicates if their pixels match exactly, or if their dHash Hamming distance is at most 10 and their thumbnail mean
  absolute difference at most 7 (out of 255); the threshold was set by inspecting the borderline pairs. This gives 40
  edges, 64 images in 26 groups (9 exact pairs, mostly NWPU airport and palace; 4 groups cross splits, 5 cross
  datasets). The rule is deliberately liberal, so it also links look-alike plain textures (meadow, desert, sea); a link
  only forces two images into the same half, or removes a training image from the pools, so the cost is small.
  - Excluded as duplicates of test images: train rsicd/farmland_290.jpg and nwpu/{airport_289, meadow_200,
    meadow_237}.jpg, and val nwpu/palace_595.jpg (an exact copy of test palace_669.jpg).
  - Training duplicate groups (including 5 cross-dataset groups) are kept inside one half, so the text pool and the
    image pool never contain the same picture.
  - Limitation: dHash only catches aligned near-copies. Shifted or overlapping crops of the same place were not
    searched for, for example consecutive UCM tiles, which mostly share a split anyway.
- **UCM `2100.tif`** (test, tennis court) is missing from the KhangTruong/UCM mirror and is filled with UC Merced
  `tenniscourt/tenniscourt99.tif` (256x256, untouched bytes). The UCM-Captions numbering is k.tif = class[(k-1)//100],
  index (k-1)%100, with classes sorted alphabetically; this mapping was verified pixel-wise against the 2,099 mirror
  TIFFs (the few mismatches are originals that are not 256x256, which UCM-Captions resized, and three rotated or
  flipped copies of the same scene).
- **The UCM mirror's caption columns are ignored.** The `raw*` columns of the KhangTruong/UCM parquet are misaligned
  with the filenames (844 of 2,099 rows: the uploader paired lexicographically sorted files with numerically ordered
  captions). Captions come only from `dataset.json`, keyed by filename; the image bytes are keyed by their own embedded
  original name (`image.path`).
- **NWPU `airplane_111.jpg`** (train) is missing from the official `NWPU_images.tar.gz` and is taken from the
  NWPU-RESISC45 tar (same image set and filenames). It falls in half A, so it is not in `images.parquet`.
- **Caption handling.** `text.parquet` drops exact repeats within one image (13,319 rows), mostly RSICD padding, where
  4,853 of 10,921 images have a single unique sentence repeated 5 times. test and val keep all 5 references as
  published. The only normalisation is whitespace collapsing; the original casing and the spaced " ." are kept.

## Metric

Captions are scored against the 5 references by `prh.metrics.caption_scores` (pycocoevalcap, lower-cased, punctuation
removed): BLEU-4, CIDEr, METEOR (which needs java) and ROUGE-L. The score reported for this domain is **CIDEr** on the
pooled test rows of the four datasets; `platonic.domain caption` also logs BLEU-4 and CIDEr per dataset, since
published numbers are per dataset.

## Anchor

`facebook/dinov3-vitl16-pretrain-sat493m`: DINOv3 ViT-L/16 (300M parameters) pretrained on SAT-493M (493M 512x512
Maxar RGB orthorectified tiles at 0.6 m ground sampling distance, close to the 0.3-0.5 m of RSICD, UCM, NWPU and
Sydney).

- **Training, no text.** Pure image self-supervision (DINO self-distillation, iBOT masked-image modelling, KoLeo and
  Gram anchoring), per the model card; the ViT-L is distilled from the satellite ViT-7B, itself image-only on the same
  SAT-493M data. No captions, no CLIP or text tower, no labels.
- **Licence and access.** DINOv3 License (a custom Meta licence, "other" on Hugging Face; `LICENSE.md` in the
  repository): a non-exclusive, royalty-free grant to use, modify and redistribute, with trade-control restrictions (no
  ITAR, military or espionage use). The repository is gated with manual approval: request access on its Hugging Face
  page and log in (`huggingface-cli login` or `HF_TOKEN`) before the first embedding. The weights
  (`model.safetensors`) are 1.2 GB.
- **Reading.** It loads with transformers >= 4.56 (`AutoModel`, model type `dinov3_vit`). `platonic/domain.py`
  (`_hf_images`) applies the repository's own image processor and reads the [CLS] token of the last hidden state,
  1,024-d.
- **Excluded.** Caption-trained encoders such as RemoteCLIP, GeoRSCLIP and SkyCLIP.

## Larger image-free text corpus: SkyScript (optional)

- Source: https://github.com/wangzhecheng/SkyScript (Wang et al., AAAI 2024), files on
  `https://opendatasharing.s3.us-west-2.amazonaws.com/SkyScript/`. Repository licence MIT. No separate licence is
  stated for the captions; they are derived from OpenStreetMap tags, so OSM's ODbL 1.0 attribution and share-alike
  plausibly apply.
- How the text was made:
  - `title` and `title_multi_objects` are assembled by rules from OSM tags, not written by any VLM. CLIP was used only
    on tag text (a logistic-regression "is this tag visually groundable" classifier), never on the images.
  - The filtered CSVs (top 30% or 50%) were selected by CLIP image-text similarity and are deliberately not used,
    because that selection depends on the images.
  - `*_language_polished.csv` (`title_raw`): ChatGPT rewrites of the OSM tags, written from the tags, not from the
    images.
- Downloaded: only the two unfiltered CSVs, 1.2 GB and 0.54 GB (5,144,634 and 4,696,441 rows). No SkyScript image is
  downloaded (the images are 6 zips totalling about 74 GB).
- `extra_skyscript_text.parquet` holds the unique strings per source: `rule_multi` 2,335,664 rows (about 33.5 words
  each), `rule_single` 155,277 rows (about 15.3 words), `llm_polished` 98,460 rows (about 9.0 words). Style example: "a
  satellite image of road of service with oneway, surrounded by road of crossing; ...". These texts are very unlike
  RSICD-style sentences. SkyScript images are a different collection from the four benchmarks, and only text is used,
  so there is no pairing.
- Also considered and not downloaded: RSTeller (HF `SlytherinGe/RSTeller`, apache-2.0; language-model captions written
  from OSM data, shipped inside 84 GB of image and text shards), and RS5M, GeoChat, SkyEye and similar, whose captions
  are written by VLMs from the images and are excluded by design.

## Caveats

- These captions are highly templated: 50.0% of the `text.parquet` rows (38,448 of 76,956; 31,267 unique strings)
  also appear verbatim among the test references. This is a property of the datasets, not a leak (text and test come
  from disjoint images), but caption scores may look high from matching templates alone.
- **Class names are in the file paths** (for example `.../RSICD_images/airport_1.jpg`,
  `.../NWPU_images/airplane/airplane_001.jpg`; UCM and Sydney use numbers). Models must read pixels only, never path
  strings.
- `val.parquet` and `test.parquet` mix datasets, and NWPU makes up 82% of the `text.parquet` rows.
