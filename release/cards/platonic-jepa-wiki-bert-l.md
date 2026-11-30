---
license: apache-2.0
language: en
library_name: transformers
pipeline_tag: feature-extraction
base_model: google-bert/bert-large-uncased
tags: [jepa, lejepa, self-supervised, text-encoder, platonic-representation-hypothesis]
datasets: [galilai-group/platonic-views-wikipedia-10m]
---

# Platonic JEPA: BERT-L on English Wikipedia

A 335M-parameter text encoder trained with LeJEPA on 10M English Wikipedia sentences, each with two photographs
imagined by Qwen2.5-7B-Instruct from the sentence alone, for 300M samples. It starts from Google's masked-LM BERT-large
weights and keeps their uncased tokenizer. It is the text model of *Platonic Reasoning: Open-World Multimodal Reasoning
Without Training on Paired Data* (Balestriero and LeCun, 2026) that aligns best with DINOv2, although it never saw an
image.

[Code](https://github.com/galilai-group/platonic-reasoning) · [Demo](https://huggingface.co/spaces/galilai-group/platonic-reasoning) · [All models](https://huggingface.co/collections/galilai-group/platonic-reasoning-6b0b044858bd6cabd5247b07) · Paper: arXiv, coming soon

## Intended use

- Research on representational convergence: it gives the highest WIT-1024 alignment of the paper (mutual 10-NN with
  DINOv2-g .195 for seeds 0 and 1), against .188 for the base-size Platonic JEPA and .169 for the best of 30 language
  models (Qwen2.5-72B).
- For sentence embeddings or for decoding captions, prefer the base-size Platonic JEPA, shipped as `text_jepa/` of
  [`galilai-group/platonic-captioner-photo`](https://huggingface.co/galilai-group/platonic-captioner-photo): MTEB
  scores are on par, and the photo decoder trained through this encoder scored lower (COCO test CIDEr 85.9 against
  92.0, both with 3 beams and 32 samples).

## Usage

The embedding is the last-layer `[CLS]` token of inputs truncated to 64 tokens (`add_pooling_layer=False`);
`mean.safetensors` is an optional centring:

```python
from transformers import AutoModel, AutoTokenizer
tok = AutoTokenizer.from_pretrained("galilai-group/platonic-jepa-wiki-bert-l")
model = AutoModel.from_pretrained("galilai-group/platonic-jepa-wiki-bert-l", add_pooling_layer=False).eval()
z = model(**tok(["A red kite above a beach."], return_tensors="pt", truncation=True, max_length=64)).last_hidden_state[:, 0]
```

## Evaluation

| benchmark | this encoder | base-size Platonic JEPA |
|---|---|---|
| WIT-1024 mutual 10-NN, DINOv2-g (seed 0 / seed 1) | **.195 / .195** | .188 |
| Flickr30k test R@1 (rotation, DINOv2-g) | .343 | .355 |
| MTEB STS / classification / clustering / reranking | 61.7 / 58.9 / 32.0 / 49.4 | 62.3 / 59.2 / 31.7 / 49.5 |
| MTEB retrieval / pair classification | 12.3 / 47.6 | 13.6 / 50.6 |

## Files

| path | content |
|---|---|
| `model.safetensors`, `config.json` | the encoder as a `transformers` `BertModel` (about 1.34 GB in fp32) |
| tokenizer files | the uncased BERT tokenizer, 64 tokens |
| `mean.safetensors` | the mean embedding used for centring |
| `LICENSE` | Apache-2.0 |

## Limitations

It is not a competitive general sentence embedder, it is colour-blind like its anchor, and it reads English only, up to
64 tokens. It is three times larger than the base-size Platonic JEPA for a small gain in alignment.

## Licences

- This encoder: Apache 2.0 (`LICENSE`). Initialization: Google BERT-large, uncased (Apache 2.0).
- Training data: English Wikipedia sentences (CC BY-SA 4.0) and views by Qwen2.5-7B-Instruct (Apache 2.0), released as
  [`galilai-group/platonic-views-wikipedia-10m`](https://huggingface.co/datasets/galilai-group/platonic-views-wikipedia-10m).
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
