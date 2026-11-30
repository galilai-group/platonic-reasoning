---
license: apache-2.0
language: en
pipeline_tag: text-generation
base_model: Qwen/Qwen3-8B-Base
tags: [visual-question-answering, vqav2, coco, platonic-representation, jepa]
---

# Platonic decoder: visual question answering

A language model that answers short questions about a photograph from a single vector: the photograph's embedding in
the space of the Wikipedia Platonic JEPA, mapped from frozen vision encoders trained without text. The decoder,
Qwen3-8B-Base, was fine-tuned on text alone, and no network in the pipeline was trained on image-text pairs. From
*Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data* (Balestriero and LeCun, 2026).

[Code](https://github.com/galilai-group/platonic-reasoning) · [Demo](https://huggingface.co/spaces/galilai-group/platonic-reasoning) · [All models](https://huggingface.co/collections/galilai-group/platonic-reasoning-6b0b044858bd6cabd5247b07) · Paper: arXiv, coming soon

## How it works

- **Photo to vector.** DINOv2-g, DINOv3-L and DINOv3-7B features of the photo are carried into the JEPA's space
  (768-d) by the rotation of
  [`galilai-group/platonic-captioner-photo`](https://huggingface.co/galilai-group/platonic-captioner-photo)
  (`rotation.safetensors`, fitted on all 82,783 COCO training pairs).
- **Decoder** (`decoder/`): Qwen3-8B-Base (`decoder/lm/`) with a soft prompt of 10 input vectors
  (`decoder/prefix.safetensors`), then `Question: <question> Answer:`, greedy, up to 8 new tokens.
- **Training, text only.** A text-only language model (Qwen2.5-7B-Instruct) wrote five questions and short answers for
  each COCO training caption; the decoder learned to answer from the JEPA embedding of the caption, never from the
  caption itself (noise 2.0, 2 epochs of 125,000 questions, learning rate 1e-5, token embeddings frozen). It was chosen
  on validation over a Qwen2.5-7B decoder.

## Usage

```python
# pip install "platonic-reasoning[captioners] @ git+https://github.com/galilai-group/platonic-reasoning"
import json, PIL.Image, platonic_reasoning as pr
from huggingface_hub import snapshot_download

photo = snapshot_download("galilai-group/platonic-captioner-photo", allow_patterns=["config.json", "rotation.safetensors"])
rot, anchor = pr.load_map(f"{photo}/rotation.safetensors"), json.load(open(f"{photo}/config.json"))["anchor"]
z = rot(pr.embed(anchor, [PIL.Image.open("photo.jpg")]).double())   # the photo in the JEPA's space (82,783-pair rotation)
dec = pr.PlatonicDecoder.from_pretrained("galilai-group/platonic-decoder-vqa")
print(dec.answer(["What color is the bus?"], z))
```

Only the photo captioner's rotation and config are downloaded, not its decoder. The decoder's weights ship in
bf16 (about 17 GB; the scores were measured with its fp32 weights). The loader runs it in fp32 (about 33 GB) next to the
three image encoders (about 33 GB): an 80 GB GPU.

## Evaluation

VQAv2 validation questions on the 4,700 test images of the COCO Karpathy split, VQA accuracy:

| input | VQA accuracy |
|---|---|
| **this decoder**, the photo through the rotation on 82,783 pairs | **47.5** |
| the photo's own COCO caption, through the JEPA | 47.1 |
| no input (the decoder's language prior) | 37.8 |

The mapped photo answers as well as the photo's own human caption. With fewer pairs (maps not shipped): 44.1 with 10
pairs, 46.8 with 100 and with 1,000, 47.5 with 10,000. VLMs trained on image-text pairs are far ahead: Qwen3.8-27B
zero-shot 81.5, Gemma-4-31B 76.1.

## Files

| path | content |
|---|---|
| `decoder/` | the fine-tuned Qwen3-8B-Base (`lm/`, bf16), its soft prompt (`prefix.safetensors`) and its prompt and decoding settings (`config.json`) |
| `config.json` | the repository's kind and its decoder folder |
| `platonic_inference.py` | a thin wrapper around the `platonic_reasoning` package |
| `LICENSE` | Apache-2.0 |

## Limitations

- Vision–language models trained on image–text pairs answer far better (see Evaluation).
- The decoder sees the photo only through one vector of the JEPA's space: what the map loses, such as colour, which the
  DINO anchors are trained to ignore, cannot be recovered. Answers are short, in VQAv2 style.

## Licences

- Base model: Qwen3-8B-Base, Apache-2.0. This fine-tune: Apache-2.0 (`LICENSE`).
- Training text: questions written by Qwen2.5-7B-Instruct (Apache-2.0) on COCO captions (CC BY 4.0).
- At test the rotation reads DINOv3 features: the DINOv3 License applies (see `galilai-group/platonic-captioner-photo`).
- VQAv2 was only used to evaluate; nothing of it ships. No restricted or credentialed data.

## Citation

```bibtex
@article{balestriero2026platonicreasoning,
  title  = {Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data},
  author = {Balestriero, Randall and LeCun, Yann},
  year   = {2026},
  note   = {arXiv preprint}
}
```
