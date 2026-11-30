---
license: mit
language: en
pipeline_tag: feature-extraction
tags: [text-to-image-retrieval, photo-search, jepa, platonic-representation-hypothesis, no-paired-training]
---

# Platonic search: photographs from words

Text-to-photo search in which no network was trained on image–text pairs and no text encoder read text written by an
image-captioning model. Frozen DINO encoders read the photos; three Platonic JEPAs, trained on text alone, read the
query; one linear map per JEPA, fitted on COCO image–caption pairs, is the only component that sees pairs. The three
scores are added after each is corrected for hubness (CSLS). From *Platonic Reasoning: Open-World Multimodal Reasoning
Without Training on Paired Data* (Balestriero and LeCun, 2026).

[Code](https://github.com/galilai-group/platonic-reasoning) · [Demo](https://huggingface.co/spaces/galilai-group/platonic-reasoning) · [All models](https://huggingface.co/collections/galilai-group/platonic-reasoning-6b0b044858bd6cabd5247b07) · Paper: arXiv, coming soon

## How it works

1. **Anchor (frozen, not shipped):** DINOv2 ViT-g/14, DINOv3 ViT-L/16 and DINOv3 ViT-7B/16 (timm weights), each read at
   its CLS and mean patch tokens and concatenated. None of them was trained with text.
2. **Text side (`jepas/`):** three BERT text JEPAs trained on text only. Human COCO captions and web alt-texts are used
   as text only, and the views are imagined by a text-only language model (Qwen2.5-7B-Instruct) from the text alone,
   with no image and no image captioner:
   - `coco-imagine`: COCO training captions (Karpathy train and restval; never a validation or test caption), each with
     imagined rewrites;
   - `web-imagine-detail`: web alt-texts of Recap-DataComp-1B, each with rewrites in which the language model imagines
     the image from the alt-text alone (the recaptions written by LLaVA are not used);
   - `wiki`: English Wikipedia sentences with two imagined photographs each (the Platonic JEPA of the paper).
3. **Maps (`maps/`):** per member, `photo -> (photo - mu_a) @ W`, fitted on the 82,783 COCO 2014 training pairs: the
   feature-space ridge for `coco-imagine` and `web-imagine-detail`, the orthogonal rotation for `wiki` (each chosen on
   300 validation photos).
4. **Score:** per member, CSLS, `2 cos(query, photo) - hub(photo)`, where `hub` is the photo's mean cosine to its 10
   nearest corpus texts (`corpus/`); the members' scores are standardized over the collection and added.

## Usage

```python
# pip install torch torchvision timm transformers safetensors huggingface_hub pillow
from huggingface_hub import snapshot_download
import sys, PIL.Image
folder = snapshot_download("galilai-group/platonic-search-photo")
sys.path.insert(0, folder)
from platonic_search import PhotoSearch

s = PhotoSearch(folder).index([PIL.Image.open(p).convert("RGB") for p in paths])   # GPU recommended
print(s.search("a black dog on the grass", k=5))                                     # [(photo index, score), ...]
```

## Evaluation

COCO Karpathy test photos (4,700; 300 more served to choose the members, maps and scores), each photo's first human
caption as the query, recall of that photo:

| text side | trained on text written by a captioning model? | R@1 | R@10 |
|---|---|---|---|
| this repository (three members, fused) | no | 23.1 | 61.3 |
| best single member (`coco-imagine`, ridge, CSLS) | no | 18.7 | 56.5 |
| `wiki` alone, rotation, plain cosine | no | 13.3 | 42.2 |
| a JEPA trained on Recap-DataComp with its LLaVA recaptions (map chosen on validation: ridge) | yes | 22.5 | 58.5 |

## Files

| path | content |
|---|---|
| `jepas/` | the three text JEPAs as `transformers` `BertModel` folders with their tokenizers |
| `maps/` | one map per member (`W`, `mu_a`, `mu_b`) |
| `corpus/` | per member, the unit directions of its corpus texts (the hubness term; no texts) |
| `config.json` | anchor, members, score |
| `platonic_search.py`, `platonic_captioner.py` | the loader (`PhotoSearch`) and the DINO anchor |
| `LICENSE`, `LICENSE-DINOv3.md` | MIT; a copy of the DINOv3 License, which governs the DINOv3 features the maps read |

## Intended use and limitations

- Research on vision–language alignment without paired training, and the demo's Photographs tab.
- The maps use all 82,783 COCO training pairs, and the search is best on photographs like COCO's.
- Models trained on hundreds of millions of image–text pairs retrieve far better; this repository is not a
  replacement for them.

## Licences

- This repository (text JEPAs, maps, corpus directions, code): MIT (`LICENSE`). The JEPAs were trained from
  scratch.
- Training text: COCO captions (CC BY 4.0), Recap-DataComp-1B alt-texts, Wikipedia (CC BY-SA 4.0); rewrites by
  Qwen2.5-7B-Instruct (Apache 2.0). The maps use COCO training pairs.
- Anchors, not redistributed: DINOv2 (Apache 2.0); DINOv3 ViT-L and ViT-7B (DINOv3 License, copied in `LICENSE-DINOv3.md`), which governs their use, including the
  maps fitted on their features; acknowledge DINOv3 in publications.

## Citation

```bibtex
@article{balestriero2026platonicreasoning,
  title  = {Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data},
  author = {Balestriero, Randall and LeCun, Yann},
  year   = {2026},
  note   = {arXiv preprint}
}
```
