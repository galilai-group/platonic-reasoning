# Domain `cxr`: chest X-ray report generation (IU X-ray)

No image-text pair is used for training: the text corpus and the image pool come from disjoint IU X-ray studies, and
the validation and test pairs are only used for choosing and scoring. No disease label (NIH labels, IU MeSH or
Problems tags) is downloaded into the domain or read by any script. Raw data live in `runs/domains_raw/cxr/` (`RAW`
below); the tables are written to this folder (`OUT`).

## Files

| file | rows | columns | content |
|---|---|---|---|
| `text.parquet` | 1,034 | `text`, `impression`, `study_id`, `source` | IU reports of R2Gen-train half A: `text` = FINDINGS (exactly R2Gen's `report`), `impression` = IMPRESSION (2 rows null) |
| `images.parquet` | 113,194 | `path`, `study_id`, `source` | unlabeled pool: 1,074 frontal IU images of R2Gen-train half B (1,032 studies, `source=iu_xray_r2gen_trainB`) + 112,120 NIH ChestX-ray14 images (`source=nih_cxr14`, `study_id` null) |
| `test.parquet` | 590 | `path`, `captions`, `impression`, `study_id` | all R2Gen test studies; `path` = first frontal image; `captions` = [FINDINGS] |
| `val.parquet` | 294 | same as test | R2Gen val (296) minus 2 lateral-only studies (CXR1699_IM-0459, CXR2499_IM-1023) |
| `scripts/` | | | `fetch_nih.sh`, `build_iu.py`, `build_pool.py` |

All image paths are absolute. Reports average 31.9 words. The text corpus that Platonic View Search rewrites for this
domain is the larger text-only domain [`cxr-rex`](../cxr-rex/README.md) (ReXGradient-160K reports, which also holds
the domain's `modality.txt`), and the training pairs that the pairs curves fit maps on form the separate domain
[`cxr-train`](../cxr-train/README.md), built by `python -m scripts.train_pairs cxr`.

## Splits and disjointness

- The R2Gen split of IU X-ray (train 2,069 / val 296 / test 590 studies) covers 2,955 of the 3,955 IU reports: R2Gen
  excludes studies without findings or with fewer than 2 images, and the 382 IU studies with findings outside the
  split are unused.
- Halves: the R2Gen training studies are sorted and permuted with `numpy.random.default_rng(0).permutation`; the first
  1,034 form half A (text) and the other 1,035 half B (images). The text, pool, validation and test study sets are
  pairwise disjoint, and no validation or test image is in the pool. R2Gen splits by study and IU has no patient id
  (the `IM-xxxx` numbers recur across 625 of 1,990 groups with no documented meaning), so patient-level disjointness is
  not guaranteed, as in the literature.
- Frontal selection: R2Gen's `i.png` is the i-th Open-i file of the study in sorted filename order, and the view tag of
  each file comes from `indiana_projections.csv`. Three studies whose R2Gen image count differs from Open-i were tagged
  by eye (`MANUAL` in `build_iu.py`); their 4 extra R2Gen images are blank or noise and are excluded. Eight R2Gen
  studies are lateral-only: 2 in val (dropped there) and 3 in half B (no pool image).
- The pool is 99% NIH (a different hospital, with many AP and portable studies) and 1% IU; filter on `source` if
  needed.

## Sources and licences

1. **IU X-ray / Open-i (Indiana University Chest X-ray Collection)**, Demner-Fushman et al., JAMIA 2016,
   doi:10.1093/jamia/ocv080. Licence: CC BY-NC-ND 4.0 (as distributed by NLM Open-i); open, no agreement. The images
   and reports are taken from the R2Gen release (Chen et al., EMNLP 2020, https://github.com/zhjohnchan/R2Gen), since
   the NLM Open-i tarballs were unavailable when the domain was built: `iu_xray.zip` from the Google Drive link of the
   R2Gen README (1,109,798,311 bytes, sha256 `924bd5ef549c642c29a60e18d42c5882b40d263020eae000540dc7ede7c7f6b6`),
   holding `annotation.json` (`report` = FINDINGS) and 6,091 Open-i PNGs (512 px wide, 362-668 px high). Reports keep
   the Open-i de-identification tokens `XXXX`; R2Gen-style evaluation usually lowercases and strips them.
   - View tags and IMPRESSION: `indiana_projections.csv` and `indiana_reports.csv` of the Kaggle dataset
     raddar/chest-xrays-indiana-university (derived from Open-i), fetched from the copy in the public Hugging Face
     Space `shadowsilence/MediSim` (`data/`). Only `uid, filename, projection` and `uid, findings, impression` are kept
     (`RAW/iu_meta/indiana_projections.csv`, `RAW/iu_meta/indiana_reports_text.csv`); the MeSH and Problems label
     columns are dropped and the original files deleted. R2Gen's `report` equals Kaggle's `findings` for all 2,955
     studies.
2. **NIH ChestX-ray14** (Wang et al., CVPR 2017): 112,120 frontal PNGs, 1024 x 1024 grayscale, 42 GB. "No
   restrictions on the use of the NIH chest x-ray images"; attribution: link https://nihcc.app.box.com/v/ChestXray-NIHCC,
   cite the paper and acknowledge the NIH Clinical Center. Only the 12 image zips are downloaded, from the Hugging
   Face mirror `alkzar90/NIH-Chest-X-ray-dataset` (`data/images/images_{001..012}.zip`); `Data_Entry_2017*.csv`,
   `BBox_List_2017.csv` and the split lists are not downloaded.

Larger English report corpora all require a data use agreement: ReXGradient-160K (used as the text-only domain
`cxr-rex`), CheXpert Plus, MIMIC-CXR, PadChest (Spanish) and the RRG24 shared-task sets built from them. Unofficial
ungated re-uploads of such data are deliberately not used.

## Download and build

From the repository root:

```bash
RAW=$PWD/runs/domains_raw/cxr
OUT=$PWD/data/domains/cxr
mkdir -p $RAW/r2gen_iu $RAW/iu_meta $RAW/logs
SB="sbatch $SLURM_CPU --cpus-per-task=16 --mem=64G --time=6:00:00"
# IU (R2Gen release) and extraction
curl -sL -o $RAW/r2gen_iu/iu_xray.zip "https://drive.usercontent.google.com/download?id=1c0BXEuDy8Cmm2jfN0YYGkQxFZd2ZIoLg&export=download&confirm=t"
$SB --wrap "python -I -c \"import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])\" $RAW/r2gen_iu/iu_xray.zip $RAW/r2gen_iu/extracted"
# IU view tags and report sections, keeping only the non-label columns
curl -sL -o $RAW/iu_meta/medisim_indiana_projections.csv https://huggingface.co/spaces/shadowsilence/MediSim/resolve/main/data/indiana_projections.csv
curl -sL -o $RAW/iu_meta/medisim_indiana_reports.csv https://huggingface.co/spaces/shadowsilence/MediSim/resolve/main/data/indiana_reports.csv
(cd $RAW/iu_meta && python -I -c "import pandas as pd
pd.read_csv('medisim_indiana_reports.csv')[['uid','findings','impression']].to_csv('indiana_reports_text.csv',index=False)
pd.read_csv('medisim_indiana_projections.csv')[['uid','filename','projection']].to_csv('indiana_projections.csv',index=False)" && rm medisim_*.csv)
# NIH images, then remove the macOS metadata folders of the zips
$SB -o $RAW/logs/fetch_nih_%j.log --wrap "nice -n 10 bash $OUT/scripts/fetch_nih.sh"
rm -rf $RAW/nih/extracted/__MACOSX     # after the job has finished
# build all parquets and open every path
$SB -o $RAW/logs/build_%j.log --wrap "cd $RAW && export OMP_NUM_THREADS=4 && python -I $OUT/scripts/build_iu.py $RAW $OUT && python -I $OUT/scripts/build_pool.py $RAW $OUT"
```

Raw sizes: `RAW/r2gen_iu` 2.1 GB (zip and extracted files), `RAW/nih/extracted/images` 42 GB, `RAW/iu_meta` 4 MB
(which also holds `iu_r2gen_images_views.csv`, the view tag of each of the 6,091 R2Gen images, and
`images_iu.parquet`).

## Metric

Generated reports are scored by their findings, read by CheXbert (`platonic/chexbert.py`, the published weights): the
macro-F1 over the abnormal observations with at least 10 positive references on test (3 on the 294 validation rows),
and the micro-F1 over the 14 observations (`python -m scripts.cxr_curve`; `python -m paper.tables cxr_findings`). The
validation pairs choose, the test pairs report. In the Platonic View Search table (views from `cxr-rex`, scored on this
domain) the score is the search's reward: the R@1 over the distinct texts through one rotation fitted on half of the
validation pairs and scored on the other half, averaged over five random halvings, with mutual 10-NN breaking ties
(`python -m platonic.domain reward`).

## Anchor

`microsoft/rad-dino`: RAD-DINO (Perez-Garcia et al., "Exploring scalable medical image encoders beyond text
supervision", Nature Machine Intelligence 2025), Hugging Face revision 110cbc18d5133582e320b43d53bf5c44e410c936, MIT
licence (https://huggingface.co/microsoft/rad-dino/blob/main/LICENSE), not gated. It is a DINOv2 ViT-B/14, initialised
from DINOv2 (itself image-only) and continued with DINOv2/iBOT self-supervision on 882,775 chest X-rays (MIMIC-CXR
368,960; CheXpert 223,648; NIH-CXR 112,120; PadChest 136,787; BRAX 41,260). No text and no labels were used in
training. IU X-ray is not in its training set, so the IU validation and test images are unseen; it did see every NIH
ChestX-ray14 image (without labels), which only concerns the unlabeled pool.

`platonic/domain.py` reads it with the stock `transformers` `AutoModel` and `AutoImageProcessor` (no remote code) and
takes the [CLS] token of the last hidden state (768-d), as the official `rad_dino` package does. Preprocessing
(`BitImageProcessor`): convert to RGB, resize the shortest edge to 518 (bicubic), centre crop 518 x 518, scale to
[0, 1] and normalise with mean 0.5307 and std 0.2583 on all channels. The IU images are small (512 px wide, 362-668 px
high), so their short side is upsampled to 518; the NIH images are 1024 x 1024.
