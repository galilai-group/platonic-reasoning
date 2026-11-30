# Domain `msrvtt`: video <-> English caption (MSR-VTT, captioning split of Xu et al. 2016)

No video-text pair is used for training: the text corpus and the video pool come from disjoint halves of the 6,513
MSR-VTT training clips, and the validation and test pairs are only used for choosing and scoring.

## Files

| file | rows | columns | content |
|---|---|---|---|
| `test.parquet` | 2,990 | `path`, `captions` (list of 20 str), `id` | the whole captioning test split (videos 7010-9999), 59,800 references |
| `val.parquet` | 300 | same | 300 of the 497 official validation clips (6513-7009), `numpy.random.default_rng(0).choice(497, 300)` |
| `text.parquet` | 56,164 | `text` | every caption of train half A (3,256 clips x 20 = 65,120), exact duplicates dropped; text only |
| `images.parquet` | 3,257 | `path`, `id` | the videos of train half B (no caption attached): the unlabeled pool |
| `modality.txt` | | | `video clip` (the words that fill the generic view prompts) |
| `scripts/build.py` | | | builds this folder from the raw copy |

The build also writes `stats.json` with its counts, overlap checks and durations. `path` is the absolute `.mp4` path in
the local copy `$MSRVTT/videos/` (nothing is copied), and `id` is `video<i>`. All 10,000 clips are 320 x 240, last
9.6-30.0 s (mean 14.9 s) and run at 10-30 fps (mostly 29.97, 25, 30 or 23.98); the build opens every clip with decord
and decodes its first frame.

## Splits and leakage

The standard captioning split of MSR-VTT (Xu et al., CVPR 2016): train video0-6512 (6,513), val 6513-7009 (497), test
7010-9999 (2,990), 20 captions per clip. The 2017 v2.0 `annotations/MSRVTT_data.json` marks all 10,000 clips `train`
(the 2017 challenge merged the splits), so the split is taken from the video ids, and `build.py` asserts that it equals
`splits/collaborative-experts/{train,val,test}_list_full.txt` (the "full" split lists of Liu et al.'s collaborative
experts release). This is not the 1k-A retrieval split (`MSRVTT_JSFUSION_test.csv`, 9k/1k) that prh-proof uses for
retrieval; captioning papers report CIDEr on the 2,990-clip test split.

- Train halves: the training clips are sorted by id and permuted with `numpy.random.default_rng(0)`; A is the first
  3,256 (captions only) and B the last 3,257 (videos only). No id is in two of A, B, val and test. The videos of A and
  the captions of B stay unused on disk (the json holds every caption).
- Same source video: MSR-VTT's 10,000 clips come from 7,180 YouTube videos and the official split is by source video,
  so no YouTube URL is shared between train, val and test.
- Text: 1,875 of the 56,164 text rows equal some test caption verbatim (generic sentences such as "a man is singing").
  They come from other clips, so they are not pair leakage, and are kept (as in `audiocaps`).
- Test references are kept exactly as released (`sen_id` order, whitespace stripped), including the few clips that
  repeat a caption among their 20: the standard coco-caption evaluation of MSR-VTT uses all 20 as given.
- Re-uploads: MSR-VTT holds a few near-identical clips under different YouTube ids. By anchor features (centred cosine
  above .98), 4 test clips have a near-copy in the pool (video7118~583, 7884~4776, 8832~2679, 9623~337), and test clips
  8397 and 9381 are copies of each other; the other near-pairs are overlapping segments of one YouTube video within one
  split. Pool videos carry no caption, so nothing leaks; half A, whose videos are not embedded, likely holds a similar
  handful whose captions are in `text.parquet`. Nothing is removed, so the test split stays the standard one.

## Source and licence

MSR-VTT (Xu, Mei, Yao, Rui, "MSR-VTT: A Large Video Description Dataset for Bridging Video and Language", CVPR 2016),
Microsoft Research. No licence file ships with the redistributed copies and the original site
(ms-multimedia-challenge.com) is offline; the dataset was released for research, and the clips are YouTube content
owned by their uploaders. Treat it as research use only, and do not redistribute videos or frames (e.g. in a public
demo) without checking.

## Download and build

The build reads a local copy of MSR-VTT in the layout redistributed with CLIP4Clip (github.com/ArrowLuo/CLIP4Clip):
`$MSRVTT/videos/video<i>.mp4` and `$MSRVTT/annotations/MSRVTT_data.json`, plus the split lists of the collaborative
experts release in `$MSRVTT/splits/collaborative-experts/{train,val,test}_list_full.txt`. It is the same copy that
prh-proof reads as `$PRH_MSRVTT`. From the repository root (CPU, under a minute; needs decord):

```bash
python -I data/domains/msrvtt/scripts/build.py $MSRVTT data/domains/msrvtt
```

Anchor features are computed on a GPU and cached by `platonic/domain.py` on first use
(`runs/domains/msrvtt/anchor-<anchor>.pt` for the 300 validation then 2,990 test rows, in `domain.pairs` order, and
`runs/domains/msrvtt/pool-<anchor>-20000.pt` for all 3,257 pool clips, in the `sample(random_state=0)` order of
`images.parquet`).

## Metric

The domain enters the paper through the Platonic View Search table. Its score is the search's reward: the R@1 over
the distinct texts through one rotation fitted on half of the validation pairs and scored on the other half, averaged
over five random halvings, with mutual 10-NN breaking ties (`python -m platonic.domain reward msrvtt ...`);
`python -m platonic.domain align` reports mutual 10-NN, R@1 and R@5 on the test pairs. Both read only the first of the
20 captions of a clip. Generated captions (`python -m platonic.domain caption`) are scored with pycocoevalcap (PTB
tokenizer) against all 20 references, the standard MSR-VTT protocol.

## Anchor

`facebook/vjepa2-vitl-fpc64-256`: V-JEPA 2 ViT-L/16 (300M parameters, 256 px, 64-frame clips; Assran et al., "V-JEPA 2:
Self-Supervised Video Models Enable Understanding, Prediction and Planning", arXiv 2506.09985, Meta FAIR 2025),
Hugging Face revision b3c1679b7c34d3255ef3547f27c7b226aefab26f, the pretrained encoder `vitl.pt` of
github.com/facebookresearch/vjepa2. Licence: MIT (model card and code).

It never saw text. Its objective is mask-denoising in representation space: the encoder and a predictor regress the
features that an EMA target encoder gives the masked spatio-temporal tubelets (L1 loss, stop-gradient), with no
caption, transcript, label, text encoder or image-text contrastive loss. Its data, VideoMix22M, are SSv2 (168K clips),
Kinetics-400/600/700 (733K), HowTo100M (1.1M), a curated YT-Temporal-1B (19M) and ImageNet (1M images, each repeated as
a 16-frame static video); only the pixels are used, not the ASR narrations of HowTo100M and YT-Temporal nor the class
labels of Kinetics, SSv2 and ImageNet. The YT-Temporal-1B scenes were selected by cluster-based retrieval on DINOv2
(image-only) embeddings, so no text model is involved. This is the plain pretrained encoder, not V-JEPA 2-AC, the
video-QA models aligned with a language model, or the `-ssv2`/`-diving48` repositories, which add attentive probes
trained on labels. MSR-VTT clips are YouTube videos and may overlap YT-Temporal-1B or HowTo100M, so the anchor may have
seen test videos, though never their captions.

`platonic/modalities/video.py` reads it with the stock `transformers` `VJEPA2Model` (no remote code): 64 frames at
uniformly spaced indices over the whole clip (decord), the checkpoint's own `VJEPA2VideoProcessor` (bilinear resize of
the short side to 292, centre crop 256 x 256, ImageNet mean and std), the encoder only (`get_vision_features`, no
predictor) under bfloat16 autocast, and the mean over all 32 x 16 x 16 = 8,192 tokens of the last hidden state (after
the encoder's final layer norm), 1,024-d. V-JEPA 2 itself evaluates frozen features through an attentive probe trained
on labels; average pooling is the label-free choice. The same module also provides the ViT-H and ViT-g 256-px
checkpoints (`facebook/vjepa2-vith-fpc64-256`, `facebook/vjepa2-vitg-fpc64-256`), selectable with `ANCHOR=<name>`.
Video-text models (CLIP4Clip, X-CLIP, ViCLIP, InternVideo, VideoPrism, LanguageBind) are excluded.
