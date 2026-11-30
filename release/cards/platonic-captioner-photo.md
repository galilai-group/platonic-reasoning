---
license: apache-2.0
language: en
pipeline_tag: image-to-text
base_model: Qwen/Qwen2.5-7B
tags: [image-captioning, text-only-decoder, jepa, platonic-representation-hypothesis]
---

# Platonic captioner: photographs

This captioner writes a caption for a photograph, although none of its networks was trained on image–caption pairs.
Frozen self-supervised image encoders read the photo, one rotation carries their features into the space of a text JEPA
trained on Wikipedia text alone, and a language model fine-tuned on captions as text writes the caption. It is the
strongest configuration of *Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data*
(Balestriero and LeCun, 2026), with the rotation fitted on every COCO training pair.

[Code](https://github.com/galilai-group/platonic-reasoning) · [Demo](https://huggingface.co/spaces/galilai-group/platonic-reasoning) · [All models](https://huggingface.co/collections/galilai-group/platonic-reasoning-6b0b044858bd6cabd5247b07) · Paper: arXiv, coming soon

## How it works

1. **Anchor:** DINOv2 ViT-g/14, DINOv3 ViT-L/16 and DINOv3 ViT-7B/16, frozen and never trained with text, each read at
   `[CLS]` plus its mean patch token; downloaded from their own repositories.
2. **Map:** one rotation (`rotation.safetensors`) from the anchor space into the space of the Wikipedia Platonic JEPA
   (`text_jepa/`, trained on Wikipedia text only), fitted on the 82,783 COCO training pairs. It is the only parameter
   that sees pairs.
3. **Decoder:** Qwen2.5-7B (`decoder/`), fine-tuned on Flickr30k and COCO captions as text only, to write the caption
   of a JEPA embedding. It reads a 10-token soft prompt and decodes by consensus: 3 beams and 128 samples, keeping the
   candidate most similar to the others.

## Usage

```python
# pip install "platonic-reasoning[captioners] @ git+https://github.com/galilai-group/platonic-reasoning"
import PIL.Image
from platonic_reasoning import PlatonicCaptioner

cap = PlatonicCaptioner.from_pretrained("galilai-group/platonic-captioner-photo")   # decoder weights in bf16 (about 15 GB)
a = cap.embed([PIL.Image.open("photo.jpg")])          # DINOv2-g + DINOv3-L + DINOv3-7B features
print(cap(a))                                          # rotation fitted on 82,783 COCO pairs
```

The decoder works for any modality that can be mapped into the JEPA's space. To caption another frozen encoder, load
with `PlatonicCaptioner.from_pretrained(..., jepa=True)`, which also downloads `text_jepa/`; embed your captions with
`platonic_reasoning.PlatonicJEPA(cap.dir / "text_jepa").embed(texts)`; fit `prh.align.Rotation.fit(features,
caption_embeddings)` on your own pairs; then decode with `cap.dec.generate(cap.dec.condition(z), max_len=64, beam=3,
nbest=3, samples=128)` and `prh.metrics.consensus`. `decoder/lm/` is a standard Qwen2 checkpoint, loadable with
`transformers`.

## Evaluation

COCO Karpathy test, 4,700 images not used for any choice:

| captioner | pairs | CIDEr |
|---|---|---|
| this one: rotation on COCO training pairs, consensus 3+128 | 82,783 (rotation only) | **93.0** (BLEU-4 27.0, METEOR 25.3) |
| same, 3+32 samples | 82,783 | 92.0 |
| same decoder, rotation on Flickr30k pairs from DINOv2-g + DINOv3-L, 3+32 samples | 29,000 | 66.4 |
| Feng et al. 2019, unpaired (uses a labeled detector) | none | 54.9 |
| DeCap / CapDec, text-only on CLIP (400M pairs) | 400M | 91.2 / 91.8 |

With fewer pairs (maps not shipped; 3+32 samples): 10 pairs 43.0, 100 pairs 69.1, 1,000 pairs 79.0, 10,000 pairs 87.9.
Vision–language models trained on image–text pairs caption COCO better: LLaVA-OneVision-7B reaches 136.1 zero-shot,
and Qwen2.5-VL-7B fine-tuned on 10 pairs 130.7.

## Files

| path | content |
|---|---|
| `rotation.safetensors` | anchor (13,312-d) -> JEPA (768-d) rotation and the two means, fitted on 82,783 COCO training pairs |
| `decoder/` | the fine-tuned Qwen2.5-7B (`lm/`, 7.62B parameters, bf16) and its soft-prompt MLP (`prefix.safetensors`, 768 -> 3584 -> 10 x 3584, 131M parameters) |
| `text_jepa/` | the Wikipedia Platonic JEPA as a `transformers` `BertModel`, its tokenizer and its centring mean (downloaded with `jepa=True`) |
| `corpus-coco.safetensors`, `corpus-coco.texts.json` | 67,330 COCO training captions and imagined views (texts, their unit directions in the JEPA's space and the mean): the five nearest a mapped photo are the hypotheses a language model reads, with no training (the demo's "Any LLM" reader) |
| `config.json` | anchor names, decoding settings, scores |
| `platonic_inference.py` | a thin wrapper around the `platonic_reasoning` package |
| `LICENSE`, `LICENSE-MIT.txt`, `LICENSE-DINOv3.md` | Apache-2.0 (the decoder); MIT (the rotation, text JEPA and corpus); a copy of the DINOv3 License |

## Limitations

- Captions are in COCO style: short, about 10 words. Consensus decoding samples, so outputs vary with the seed; the
  loader seeds each request with 0.
- Colour is weak, because the DINO anchors are trained to ignore it.
- The decoder's weights ship in bf16 (about 15 GB); the scores above were measured with its fp32 weights. The loader
  runs the decoder in fp32 (about 31 GB) next to the three image encoders (about 33 GB, mostly DINOv3-7B): about 65 GB
  of GPU memory, i.e. an 80 GB GPU.

## Licences

- The decoder: Apache 2.0 (`LICENSE`), as a fine-tune of Qwen2.5-7B (Apache 2.0). The rotation, the text JEPA and
  the corpus embeddings, trained from scratch: MIT (`LICENSE-MIT.txt`).
- Anchors, which are not redistributed: DINOv2 (Apache 2.0); DINOv3 ViT-L and ViT-7B (DINOv3 License), which governs
  their use: running the rotation needs DINOv3 under its own terms. A copy of the DINOv3 License ships as
  `LICENSE-DINOv3.md`; it asks publications to acknowledge DINOv3.
- Decoder training text and `corpus-coco`: COCO captions (CC BY 4.0) and Flickr30k captions (Flickr30k terms of use: non-commercial
  research), used as text only. The rotation uses COCO training pairs.
- No restricted or credentialed data.

## Citation

```bibtex
@article{balestriero2026platonicreasoning,
  title  = {Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data},
  author = {Balestriero, Randall and LeCun, Yann},
  year   = {2026},
  note   = {arXiv preprint}
}
```
