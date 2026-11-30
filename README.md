<h1 align="center">Platonic Reasoning</h1>

<p align="center"><b>Open-world multimodal reasoning without training on paired data</b></p>

<p align="center">
  <a href="https://huggingface.co/spaces/galilai-group/platonic-reasoning"><img alt="Demo" src="https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Space-yellow"></a>
  <a href="https://huggingface.co/collections/galilai-group/platonic-reasoning-6b0b044858bd6cabd5247b07"><img alt="Models" src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-galilai--group-orange"></a>
  <a href="#citation"><img alt="Paper" src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue"></a>
</p>

<p align="center"><img src="docs/teaser.webp" width="820" alt="Platonic JEPA: search views, scale the best, align by one rotation, then read modalities never paired with text"></p>

Most modalities, from EEG and histopathology to physical simulations, come with little or no paired text, yet
self-supervised encoders already learn rich representations of them. **Platonic Reasoning** lets a language model
reason about such a modality from three ingredients: a frozen encoder of the modality, unpaired text of its domain,
and a handful of paired examples that train no network. A JEPA trained on the text alone, the **Platonic JEPA**, is
aligned with the frozen encoder by a single linear map, and what the map reads is passed to a text decoder or to a
generalist reasoner.

On blind open questions about physics simulations, a generalist reasoner reading the map, with only 10 labelled
simulations, scores 66.2, while Qwen3.8 and Gemma 4 LoRA-fine-tuned on images of the same 10 simulations reach at most
51.3 (means over three draws of the pairs).

## How it works

1. **Platonic JEPA.** A text encoder trained with LeJEPA on unpaired text, each sentence paired with rewrites written
   by a language model; Platonic View Search chooses the kind of rewrite.
2. **Anchor.** A frozen self-supervised encoder of the modality (Walrus, DINOv2/v3, EAT, ...), never trained with text.
3. **Map.** One linear map from the anchor to the Platonic JEPA, fitted on the paired examples: the only parameters
   that ever see a pair.
4. **Reader.** A text-only decoder writes a caption or an answer from the mapped vector, or a generalist language
   model answers any question from the five nearest descriptions of an unpaired corpus.

## Install

```bash
pip install "platonic-reasoning @ git+https://github.com/galilai-group/platonic-reasoning"
```

The base install computes hypotheses and prompts from features. The extras `[physics]`, `[captioners]`, `[decoders]`
and `[anchors]` embed raw inputs and run the decoders, and `[paper]` reproduces the paper (see
[docs/USAGE.md](docs/USAGE.md#install)).

## Use

```python
import platonic_reasoning as pr

r = pr.from_pretrained("galilai-group/platonic-reasoner-physics")       # reasoner, captioner, decoder or JEPA, by repo id
h = r.hypotheses(r.embed(["window.npy"])[0])                            # 5 unpaired descriptions of a simulation window
print(r.ask("Which physical system is this?", hypotheses=h))            # any OpenAI-compatible endpoint (gpt-oss-120b)

pr.from_pretrained("galilai-group/platonic-captioner-photo").caption(["photo.jpg"])
pr.from_pretrained("galilai-group/platonic-jepa-wiki-bert-l").embed(["A dog runs along the beach."])
```

[docs/USAGE.md](docs/USAGE.md) covers every model, including the photo search, which ships its own loader; the [demo](https://huggingface.co/spaces/galilai-group/platonic-reasoning)
runs the physics reasoner, the photo captioner and the photo search without installing anything.

## Models

One model per application, each in its strongest configuration: the photo captioner's map is fitted on all 82,783 COCO
training pairs, and the physics reasoner's map on 100 pairs.

| model | task | frozen encoder |
|---|---|---|
| [platonic-reasoner-physics](https://huggingface.co/galilai-group/platonic-reasoner-physics) | open questions about physics simulations (The Well), answered by any language model | Walrus |
| [platonic-decoder-vqa](https://huggingface.co/galilai-group/platonic-decoder-vqa) | questions about photographs | DINOv2 + DINOv3 |
| [platonic-captioner-photo](https://huggingface.co/galilai-group/platonic-captioner-photo) | captions of photographs | DINOv2 + DINOv3 |
| [platonic-search-photo](https://huggingface.co/galilai-group/platonic-search-photo) | text-to-photo search with text encoders that never read a text written from an image | DINOv2 + DINOv3 |
| [platonic-jepa-wiki-bert-l](https://huggingface.co/galilai-group/platonic-jepa-wiki-bert-l) | the Platonic JEPA trained on Wikipedia alone | |
| [platonic-views-wikipedia-10m](https://huggingface.co/datasets/galilai-group/platonic-views-wikipedia-10m) | dataset: 10M Wikipedia sentences with two imagined views each | |

Each model card ([`release/cards/`](release/cards/)) gives the model's data, scores and licence. Only what we trained
is released; the frozen encoders are downloaded from their own repositories.

## When to use what

Following the paper's guide:

- **A vision–language model already reads your modality** (photographs, satellite images, chest X-rays, sounds):
  fine-tune it.
- **The answers come from a closed set of labels**: no view search is needed; any text encoder, the frozen encoder and
  one map fitted on about 10 pairs suffice, and with more than a few pairs per label a classifier on the frozen
  encoder is better.
- **The answers are free text and only a few pairs exist**: search the views, then use a text-only decoder for short
  answers or a generalist reasoner reading the map's five nearest descriptions for open questions.
- **Tens of thousands of pairs exist**: methods trained on the pairs catch up.

## Reproduce the paper

This repository holds the code and the instructions to rebuild the data, rerun the experiments and regenerate every
figure and table of the main paper; it ships no results. Each domain's sources, licences and build commands are in
`data/domains/<domain>/README.md`, the recipe of every trained run is in [`runs.csv`](runs.csv), the SLURM launchers
with the exact arguments of the paper's runs are in [`scripts/slurm/`](scripts/slurm/), and
[`paper/figures.sh`](paper/figures.sh) writes the figures and tables from the results. [docs/REPRODUCE.md](docs/REPRODUCE.md)
gives the order of the steps and the commands behind each figure and table.

## Citation

```bibtex
@article{balestriero2026platonicreasoning,
  title  = {Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data},
  author = {Balestriero, Randall and LeCun, Yann},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The models and datasets carry their own licences,
given in their [model cards](release/cards/); each dataset's terms are in its `data/domains/<domain>/README.md`.
